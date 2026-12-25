//! Contract tests for the prospective-memory surface (`prospective_due`),
//! ported head for head from the audited `tests/test_memory_prospective.py` and
//! driven through the public interface only.

use rhizoma_memory::prospective::{
    Intention, IntentionDraft, IntentionStatus, ProspectiveMemory, STATUSES, TRIGGER_KINDS,
    TriggerKind, cancel_intention, complete_intention, due_intentions, pending_intentions,
    trigger_event, upcoming_intentions,
};
use rhizoma_memory::{MemoryError, MemoryResult};

const NOW: &str = "2026-07-15T00:00:00+00:00";
const PAST: &str = "2026-07-01T00:00:00+00:00";
const FUTURE: &str = "2026-08-01T00:00:00+00:00";

/// Asserts the call refused with exactly `expected` as its configuration message.
fn exact_error<T: std::fmt::Debug>(result: MemoryResult<T>, expected: &str) {
    match result {
        Err(MemoryError::Configuration(message)) => assert_eq!(message, expected),
        other => panic!("expected the exact refusal {expected:?}, got {other:?}"),
    }
}

fn draft(id: &str, content: &str, trigger_kind: &str) -> IntentionDraft {
    IntentionDraft {
        id: id.to_string(),
        content: content.to_string(),
        trigger_kind: Some(trigger_kind.to_string()),
        ..IntentionDraft::default()
    }
}

fn at(id: &str, due_at: &str) -> Intention {
    Intention::at(id, format!("content of {id}"), due_at).expect("valid time-triggered intention")
}

fn on_event(id: &str, event: &str) -> Intention {
    Intention::on_event(id, format!("content of {id}"), event).expect("valid event intention")
}

fn with_created(intention: Intention, created_at: &str) -> Intention {
    intention
        .with_created_at(created_at)
        .expect("valid created_at")
}

fn with_status(
    intention: Intention,
    status: IntentionStatus,
    completed_at: Option<&str>,
) -> Intention {
    intention
        .with_status(status, completed_at.map(str::to_string))
        .expect("valid status combination")
}

fn ids(intentions: &[Intention]) -> Vec<&str> {
    intentions.iter().map(Intention::id).collect()
}

// --- closed vocabularies -------------------------------------------------------

#[test]
fn vocabularies_are_closed_and_documented() {
    assert_eq!(TRIGGER_KINDS, ["at", "event"]);
    assert_eq!(STATUSES, ["pending", "done", "cancelled"]);
    assert_eq!(TriggerKind::At.as_str(), "at");
    assert_eq!(TriggerKind::Event.as_str(), "event");
    assert_eq!(IntentionStatus::Pending.as_str(), "pending");
    assert_eq!(IntentionStatus::Done.as_str(), "done");
    assert_eq!(IntentionStatus::Cancelled.as_str(), "cancelled");
    assert_eq!(TriggerKind::parse("at").expect("parses"), TriggerKind::At);
    assert_eq!(
        TriggerKind::parse("event").expect("parses"),
        TriggerKind::Event
    );
    // The minimal valid intention of each kind and status.
    assert_eq!(at("a", NOW).trigger_kind(), TriggerKind::At);
    assert_eq!(on_event("e", "ev").trigger_kind(), TriggerKind::Event);
    for status in [
        IntentionStatus::Pending,
        IntentionStatus::Done,
        IntentionStatus::Cancelled,
    ] {
        let completed = matches!(status, IntentionStatus::Done).then_some(NOW);
        let built = with_status(at("i", NOW), status, completed);
        assert_eq!(built.status(), status);
    }
    assert!(IntentionStatus::Pending.is_pending());
    assert!(!IntentionStatus::Done.is_pending());
}

#[test]
fn trigger_kind_outside_the_closed_set_raises_the_exact_message() {
    exact_error(
        TriggerKind::parse("later"),
        "Intention trigger_kind must be 'at' or 'event', got \"later\"",
    );
    let mut bad = draft("i", "x", "later");
    bad.due_at = Some(NOW.to_string());
    exact_error(
        Intention::from_draft(bad),
        "Intention trigger_kind must be 'at' or 'event', got \"later\"",
    );
    exact_error(
        Intention::from_draft(draft("i", "x", "at")),
        "Intention 'at' trigger needs a due_at instant, got None",
    );
}

#[test]
fn status_outside_the_closed_set_raises_the_exact_message() {
    exact_error(
        IntentionStatus::parse("later"),
        "Intention status must be 'pending', 'done' or 'cancelled', got \"later\"",
    );
    let mut bad = draft("i", "x", "at");
    bad.due_at = Some(NOW.to_string());
    bad.status = Some("later".to_string());
    exact_error(
        Intention::from_draft(bad),
        "Intention status must be 'pending', 'done' or 'cancelled', got \"later\"",
    );
}

// --- field validation: one exact message per rule -------------------------------

#[test]
fn intention_validation_raises_the_exact_message() {
    let cases: Vec<(IntentionDraft, &str)> = vec![
        // identity and content
        (
            draft("", "x", "at"),
            "Intention id must be a non-empty string, got \"\"",
        ),
        (
            draft("   ", "x", "at"),
            "Intention id must be a non-empty string, got \"   \"",
        ),
        (
            draft("i", "", "at"),
            "Intention content must be a non-empty string, got \"\"",
        ),
        (
            draft("i", "   ", "at"),
            "Intention content must be a non-empty string, got \"   \"",
        ),
        // the 'at' trigger shape
        (
            draft("i", "x", "at"),
            "Intention 'at' trigger needs a due_at instant, got None",
        ),
        (
            IntentionDraft {
                due_at: Some(NOW.to_string()),
                event: Some("e".to_string()),
                ..draft("i", "x", "at")
            },
            "Intention 'at' trigger must not carry an event, got \"e\"",
        ),
        (
            IntentionDraft {
                due_at: Some("garbage".to_string()),
                ..draft("i", "x", "at")
            },
            "Intention due_at must be a timezone-aware ISO-8601 instant, got \"garbage\"",
        ),
        (
            IntentionDraft {
                due_at: Some("2026-07-15T00:00:00".to_string()),
                ..draft("i", "x", "at")
            },
            "Intention due_at must be a timezone-aware ISO-8601 instant, got \"2026-07-15T00:00:00\"",
        ),
        (
            IntentionDraft {
                due_at: Some("2026-07-15".to_string()),
                ..draft("i", "x", "at")
            },
            "Intention due_at must be a timezone-aware ISO-8601 instant, got \"2026-07-15\"",
        ),
        // the 'event' trigger shape
        (
            draft("i", "x", "event"),
            "Intention 'event' trigger needs a non-empty event name, got None",
        ),
        (
            IntentionDraft {
                event: Some("  ".to_string()),
                ..draft("i", "x", "event")
            },
            "Intention 'event' trigger needs a non-empty event name, got \"  \"",
        ),
        (
            IntentionDraft {
                event: Some("e".to_string()),
                due_at: Some(PAST.to_string()),
                ..draft("i", "x", "event")
            },
            "Intention 'event' trigger must not carry a due_at, got \"2026-07-01T00:00:00+00:00\"",
        ),
        // status and completed_at invariants
        (
            IntentionDraft {
                due_at: Some(NOW.to_string()),
                status: Some("done".to_string()),
                ..draft("i", "x", "at")
            },
            "Intention completed_at must be a timezone-aware ISO-8601 instant when status is 'done', got None",
        ),
        (
            IntentionDraft {
                due_at: Some(NOW.to_string()),
                status: Some("done".to_string()),
                completed_at: Some("garbage".to_string()),
                ..draft("i", "x", "at")
            },
            "Intention completed_at must be a timezone-aware ISO-8601 instant when status is 'done', got \"garbage\"",
        ),
        (
            IntentionDraft {
                due_at: Some(NOW.to_string()),
                completed_at: Some(PAST.to_string()),
                ..draft("i", "x", "at")
            },
            "Intention completed_at must be None unless status is 'done', got \"2026-07-01T00:00:00+00:00\"",
        ),
        (
            IntentionDraft {
                due_at: Some(NOW.to_string()),
                status: Some("cancelled".to_string()),
                completed_at: Some(PAST.to_string()),
                ..draft("i", "x", "at")
            },
            "Intention completed_at must be None unless status is 'done', got \"2026-07-01T00:00:00+00:00\"",
        ),
        // scope and created_at
        (
            IntentionDraft {
                due_at: Some(NOW.to_string()),
                scope: Some(String::new()),
                ..draft("i", "x", "at")
            },
            "Intention scope must be a non-empty string or None, got \"\"",
        ),
        (
            IntentionDraft {
                due_at: Some(NOW.to_string()),
                created_at: Some("yesterday".to_string()),
                ..draft("i", "x", "at")
            },
            "Intention created_at must be a timezone-aware ISO-8601 instant, got \"yesterday\"",
        ),
    ];
    for (bad, expected) in cases {
        exact_error(Intention::from_draft(bad), expected);
    }
}

#[test]
fn the_draft_round_trip_keeps_every_field() {
    let intention = at("i", NOW)
        .with_scope("project")
        .expect("valid scope")
        .with_created_at(PAST)
        .expect("valid created_at");
    let back = Intention::from_draft(intention.draft()).expect("round trip is valid");
    assert_eq!(back, intention);
    assert_eq!(intention.scope(), Some("project"));
    assert_eq!(intention.created_at(), Some(PAST));
    assert_eq!(intention.due_at(), Some(NOW));
    assert_eq!(intention.event(), None);
    assert_eq!(intention.completed_at(), None);
    assert_eq!(intention.content(), "content of i");
}

// --- the injectable clock: now is always validated ------------------------------

#[test]
fn now_must_be_a_timezone_aware_iso8601_instant() {
    for bad_now in ["garbage", "", "2026-07-15T00:00:00", "2026-07-15"] {
        let expected = format!("now must be a timezone-aware ISO-8601 instant, got {bad_now:?}");
        exact_error(due_intentions(&[], bad_now), &expected);
        exact_error(trigger_event(&[], "e", bad_now), &expected);
        exact_error(upcoming_intentions(&[], bad_now), &expected);
        exact_error(complete_intention(&[], "i", bad_now), &expected);
        exact_error(cancel_intention(&[], "i", bad_now), &expected);
    }
}

#[test]
fn z_suffix_instant_is_accepted_and_compares_as_utc() {
    let exact = at("z", "2026-07-15T00:00:00Z");
    assert_eq!(
        ids(&due_intentions(&[exact], NOW).expect("valid now")),
        ["z"]
    );
    let late = at("l", "2026-07-15T00:00:01Z");
    assert!(due_intentions(&[late], NOW).expect("valid now").is_empty());
    // A mixed offset form is the same instant: 02:00+02:00 == 00:00Z.
    let offset = at("o", "2026-07-15T02:00:00+02:00");
    assert_eq!(
        ids(&due_intentions(&[offset], NOW).expect("valid now")),
        ["o"]
    );
}

// --- due_intentions: the time surface -------------------------------------------

#[test]
fn due_intentions_boundary_is_inclusive() {
    let before = at("before", "2026-07-14T23:59:59+00:00");
    let exact = at("exact", NOW);
    let after = at("after", "2026-07-15T00:00:01+00:00");
    let due = due_intentions(&[before, exact, after], NOW).expect("valid now");
    assert_eq!(ids(&due), ["before", "exact"]);
}

#[test]
fn due_intentions_excludes_event_triggers_and_non_pending() {
    let event = on_event("ev", "e");
    let done = with_status(at("done", PAST), IntentionStatus::Done, Some(PAST));
    let cancelled = with_status(at("cancelled", PAST), IntentionStatus::Cancelled, None);
    assert!(
        due_intentions(&[event, done, cancelled], NOW)
            .expect("valid now")
            .is_empty()
    );
}

#[test]
fn due_intentions_order_is_total_regardless_of_insertion_order() {
    let a = with_created(at("a-first", PAST), "2026-06-20T09:00:00+00:00");
    let b = with_created(at("b-second", PAST), "2026-06-22T09:00:00+00:00");
    let c = with_created(at("c-later", NOW), "2026-06-25T09:00:00+00:00");
    let forward = due_intentions(&[a.clone(), b.clone(), c.clone()], NOW).expect("valid now");
    let backward = due_intentions(&[c, b, a], NOW).expect("valid now");
    assert_eq!(forward, backward);
    assert_eq!(ids(&forward), ["a-first", "b-second", "c-later"]);
    // A pure tie on due and created breaks by id alone.
    let twin_a = with_created(at("twin-b", PAST), "2026-06-20T09:00:00+00:00");
    let twin_b = with_created(at("twin-a", PAST), "2026-06-20T09:00:00+00:00");
    let due = due_intentions(&[twin_a, twin_b], NOW).expect("valid now");
    assert_eq!(ids(&due), ["twin-a", "twin-b"]);
}

// --- trigger_event: the event surface -------------------------------------------

#[test]
fn trigger_event_matches_exactly_and_only_pending() {
    let matching = on_event("m", "deploy-freeze");
    let other = on_event("o", "release-cut");
    let done_event = with_status(
        on_event("de", "deploy-freeze"),
        IntentionStatus::Done,
        Some(PAST),
    );
    let at_kind = at("a", PAST);
    let result = trigger_event(
        &[matching, other, done_event, at_kind],
        "deploy-freeze",
        NOW,
    )
    .expect("valid now");
    assert_eq!(ids(&result), ["m"]);
}

#[test]
fn trigger_event_matching_is_exact_string_equality() {
    let ev = on_event("m", "Deploy-Freeze");
    assert!(
        trigger_event(std::slice::from_ref(&ev), "deploy-freeze", NOW)
            .expect("valid now")
            .is_empty()
    );
    assert_eq!(
        ids(&trigger_event(&[ev], "Deploy-Freeze", NOW).expect("valid now")),
        ["m"]
    );
}

#[test]
fn due_and_trigger_are_separate_surfaces() {
    let event = on_event("ev", "e");
    let at_kind = at("a", PAST);
    assert!(due_intentions(&[event], NOW).expect("valid now").is_empty());
    assert!(
        trigger_event(&[at_kind], "e", NOW)
            .expect("valid now")
            .is_empty()
    );
}

#[test]
fn trigger_event_validates_its_event_name() {
    exact_error(
        trigger_event(&[], "", NOW),
        "trigger_event needs a non-empty event name, got \"\"",
    );
    exact_error(
        trigger_event(&[], "  ", NOW),
        "trigger_event needs a non-empty event name, got \"  \"",
    );
}

#[test]
fn trigger_event_orders_by_created_at_then_id() {
    let later = with_created(on_event("z", "e"), "2026-06-22T09:00:00+00:00");
    let earlier = with_created(on_event("a", "e"), "2026-06-20T09:00:00+00:00");
    let no_stamp = on_event("m", "e");
    let result = trigger_event(&[later, earlier, no_stamp], "e", NOW).expect("valid now");
    assert_eq!(ids(&result), ["m", "a", "z"]);
}

// --- complete_intention / cancel_intention: explicit curation --------------------

#[test]
fn complete_intention_stamps_now_verbatim() {
    let pending = at("p", FUTURE);
    let result = complete_intention(std::slice::from_ref(&pending), "p", NOW).expect("completes");
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].status(), IntentionStatus::Done);
    assert_eq!(result[0].completed_at(), Some(NOW));
    // The input is never mutated.
    assert_eq!(pending.status(), IntentionStatus::Pending);
    assert_eq!(pending.completed_at(), None);
}

#[test]
fn complete_intention_is_idempotent_and_preserves_completed_at() {
    let already = with_status(
        at("d", PAST),
        IntentionStatus::Done,
        Some("2026-06-15T12:00:00+00:00"),
    );
    let first = complete_intention(std::slice::from_ref(&already), "d", NOW).expect("completes");
    assert_eq!(first, vec![already]);
    assert_eq!(first[0].completed_at(), Some("2026-06-15T12:00:00+00:00"));
    let second = complete_intention(&first, "d", NOW).expect("completes");
    assert_eq!(second, first);
    // Completing a pending intention twice: the second call keeps the first stamp.
    let pending = at("p", FUTURE);
    let fresh = complete_intention(std::slice::from_ref(&pending), "p", NOW).expect("completes");
    let again = complete_intention(&fresh, "p", NOW).expect("completes");
    assert_eq!(again, fresh);
    assert_eq!(again[0].completed_at(), Some(NOW));
}

#[test]
fn complete_intention_refuses_a_cancelled_intention() {
    let cancelled = with_status(at("c", PAST), IntentionStatus::Cancelled, None);
    exact_error(
        complete_intention(&[cancelled], "c", NOW),
        "complete_intention: intention \"c\" is cancelled and cannot be completed",
    );
}

#[test]
fn cancel_intention_moves_pending_to_cancelled_without_stamping() {
    let pending = at("p", FUTURE);
    let result = cancel_intention(std::slice::from_ref(&pending), "p", NOW).expect("cancels");
    assert_eq!(result[0].status(), IntentionStatus::Cancelled);
    assert_eq!(result[0].completed_at(), None);
    assert_eq!(pending.status(), IntentionStatus::Pending);
    // Idempotent: cancelling an already-cancelled intention is a no-op.
    let again = cancel_intention(&result, "p", NOW).expect("cancels");
    assert_eq!(again, result);
}

#[test]
fn cancel_intention_refuses_a_done_intention() {
    let done = with_status(at("d", PAST), IntentionStatus::Done, Some(PAST));
    exact_error(
        cancel_intention(&[done], "d", NOW),
        "cancel_intention: intention \"d\" is done and cannot be cancelled",
    );
}

#[test]
fn curation_keeps_the_position_of_the_curated_intention() {
    let first = at("a", PAST);
    let second = at("b", FUTURE);
    let result = complete_intention(&[first.clone(), second.clone()], "b", NOW).expect("completes");
    assert_eq!(ids(&result), ["a", "b"]);
    assert_eq!(result[0], first);
    assert_eq!(result[1].status(), IntentionStatus::Done);
    assert_eq!(result[1].completed_at(), Some(NOW));
}

#[test]
fn unknown_id_raises_loudly() {
    let intentions = [at("p", FUTURE)];
    exact_error(
        complete_intention(&intentions, "nope", NOW),
        "complete_intention: unknown intention id \"nope\"",
    );
    exact_error(
        cancel_intention(&intentions, "nope", NOW),
        "cancel_intention: unknown intention id \"nope\"",
    );
    exact_error(
        complete_intention(&intentions, "", NOW),
        "complete_intention: intention_id must be a non-empty string, got \"\"",
    );
}

#[test]
fn duplicate_id_raises_loudly() {
    let dupes = [at("x", PAST), at("x", FUTURE)];
    exact_error(
        complete_intention(&dupes, "x", NOW),
        "complete_intention: duplicate intention id \"x\"; intention ids must be unique",
    );
    exact_error(
        cancel_intention(&dupes, "x", NOW),
        "cancel_intention: duplicate intention id \"x\"; intention ids must be unique",
    );
}

// --- pending_intentions / upcoming_intentions ------------------------------------

#[test]
fn pending_and_upcoming() {
    let p1 = at("p1", FUTURE);
    let p2 = at("p2", PAST);
    let done = with_status(at("d", PAST), IntentionStatus::Done, Some(PAST));
    let cancelled = with_status(at("c", PAST), IntentionStatus::Cancelled, None);
    let event = on_event("ev", "e");
    let all = vec![p1, p2, done, cancelled, event];
    let pending = pending_intentions(&all).expect("lists");
    assert_eq!(ids(&pending), ["p2", "p1", "ev"]);
    let upcoming = upcoming_intentions(&all, NOW).expect("valid now");
    assert_eq!(ids(&upcoming), ["p1"]);
}

#[test]
fn empty_inputs_are_the_empty_result() {
    assert!(due_intentions(&[], NOW).expect("valid now").is_empty());
    assert!(trigger_event(&[], "e", NOW).expect("valid now").is_empty());
    assert!(pending_intentions(&[]).expect("lists").is_empty());
    assert!(upcoming_intentions(&[], NOW).expect("valid now").is_empty());
}

// --- the container: ProspectiveMemory --------------------------------------------

#[test]
fn the_container_curates_explicitly_and_refuses_duplicate_ids() {
    let i1 = at("a", PAST);
    let i2 = at("b", FUTURE);
    let mem = ProspectiveMemory::new(vec![i1.clone(), i2.clone()]).expect("unique ids");
    assert_eq!(mem.len(), 2);
    assert!(!mem.is_empty());
    assert_eq!(mem.intentions(), &[i1.clone(), i2.clone()]);
    exact_error(
        ProspectiveMemory::new(vec![i1.clone(), i1.clone()]),
        "duplicate intention id \"a\"; intention ids must be unique",
    );

    // add returns a new container and refuses a duplicate id.
    let added = mem.add(on_event("ev", "e")).expect("unique id");
    assert_eq!(added.len(), 3);
    assert_eq!(mem.len(), 2);
    exact_error(
        mem.add(i1.clone()),
        "duplicate intention id \"a\"; intention ids must be unique",
    );

    // complete/cancel return new containers; nothing is ever deleted.
    let completed = mem.complete("a", NOW).expect("completes");
    assert_eq!(completed.intentions()[0].status(), IntentionStatus::Done);
    assert_eq!(mem.intentions()[0].status(), IntentionStatus::Pending);
    let cancelled = mem.cancel("b", NOW).expect("cancels");
    assert_eq!(
        cancelled.intentions()[1].status(),
        IntentionStatus::Cancelled
    );

    // The query surface delegates to the pure functions.
    assert_eq!(
        ids(&mem.due(NOW).expect("valid now")),
        ids(&due_intentions(&[i1, i2], NOW).expect("valid now"))
    );
    assert!(mem.triggered("e", NOW).expect("valid now").is_empty());
    assert_eq!(
        mem.pending().expect("lists").len(),
        pending_intentions(mem.intentions()).expect("lists").len()
    );
    assert_eq!(ids(&mem.upcoming(NOW).expect("valid now")), ["b"]);
}

#[test]
fn the_empty_container_is_valid() {
    let mem = ProspectiveMemory::new(Vec::new()).expect("empty is fine");
    assert!(mem.is_empty());
    assert!(mem.pending().expect("lists").is_empty());
}
