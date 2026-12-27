//! G2 behavior tests: the search predicate is a deterministic, testable
//! text+chip predicate, and the query survives the keystroke path — the
//! owner's named bug ("does not filter reliably") was the incremental
//! typing losing the spaces it typed. Pure — no window needed.

use rhizoma_view::model::{Filter, Kind, MemoryGraphModel, Node, search_matches};

const FIXTURE: &str = include_str!("../fixtures/sample-graph.json");

fn model() -> MemoryGraphModel {
    MemoryGraphModel::from_json_str(FIXTURE).expect("the seeded fixture validates")
}

fn node(id: &str) -> Node {
    model()
        .node(id)
        .cloned()
        .unwrap_or_else(|| panic!("node {id}"))
}

/// The predicate itself: case-insensitive substring over id, title,
/// content and tags; a blank query matches everything.
#[test]
fn search_predicate_is_deterministic_and_case_insensitive() {
    let n = node("mem_0102"); // title "Intercambio sobre el rate limiter", tags rate-limiter/nan
    assert!(search_matches(&n, "rate limiter"), "title substring");
    assert!(search_matches(&n, "RATE LIMITER"), "case-insensitive");
    assert!(search_matches(&n, "rate-limiter"), "tag substring");
    assert!(search_matches(&n, "mem_0102"), "id substring");
    assert!(search_matches(&n, "episodio"), "content substring");
    assert!(search_matches(&n, "  "), "blank query matches all");
    assert!(search_matches(&n, ""), "empty query matches all");
    assert!(!search_matches(&n, "rate limiter zzz"), "no match");
}

/// The chip predicate composes with the text query: kind ∧ text.
#[test]
fn text_and_chip_predicates_compose() {
    let m = model();
    let f = Filter {
        kinds: [Kind::Episodic].into_iter().collect(),
        query: Some("rate limiter".into()),
        ..Default::default()
    };
    let ids: Vec<&str> = f.visible_nodes(&m).iter().map(|n| n.id.as_str()).collect();
    assert_eq!(ids, vec!["mem_0102"], "episodic ∧ text");
}

/// G2 core: `set_query` keeps the spaces the user typed. The old code
/// trimmed every query, so the keystroke path ("rate" → "rate " → "ratel")
/// lost the space and multi-word searches never matched.
#[test]
fn set_query_keeps_typed_spaces() {
    let mut f = Filter::default();
    assert!(f.set_query(Some("rate".into())));
    assert_eq!(f.query.as_deref(), Some("rate"));
    // A trailing space is a real keystroke, not noise: it stays.
    assert!(f.set_query(Some("rate ".into())));
    assert_eq!(f.query.as_deref(), Some("rate "));
    // ... and the next character appends to the spaced query.
    assert!(f.set_query(Some("rate l".into())));
    assert_eq!(f.query.as_deref(), Some("rate l"));

    // An all-whitespace query clears (None), never stores blanks.
    assert!(f.set_query(Some("   ".into())));
    assert_eq!(f.query, None);
}

/// The view's keystroke path, simulated: typing "rate limiter" one
/// character at a time (append `key_char`, then `set_query`) ends with the
/// full phrase stored and the right node visible.
#[test]
fn incremental_typing_reproduces_the_full_phrase() {
    let m = model();
    let mut f = Filter::default();
    for c in "rate limiter".chars() {
        let mut q = f.query.clone().unwrap_or_default();
        q.push(c);
        f.set_query(Some(q));
    }
    assert_eq!(f.query.as_deref(), Some("rate limiter"));
    let ids: Vec<&str> = f.visible_nodes(&m).iter().map(|n| n.id.as_str()).collect();
    assert_eq!(ids, vec!["mem_0102"]);
}

/// G2 preserve: the case-folded no-op semantics stay (a case-only change
/// is not a change), and the query comparison ignores case.
#[test]
fn case_only_query_change_is_a_no_op() {
    let mut f = Filter::default();
    assert!(f.set_query(Some("MEM_0417".into())));
    assert!(
        !f.set_query(Some("mem_0417".into())),
        "case-folded query is unchanged"
    );
    assert_eq!(f.query.as_deref(), Some("MEM_0417"));
}

/// The match count the rail shows: visible nodes under the query.
#[test]
fn match_count_follows_the_query() {
    let m = model();
    let mut f = Filter::default();
    f.set_query(Some("mem_0".into()));
    let counts = f.visible_counts(&m);
    assert_eq!(counts.nodes, 16, "every seeded id starts with mem_0");
    assert_eq!(counts.total_nodes, 16);

    f.set_query(Some("rate limiter".into()));
    assert_eq!(f.visible_counts(&m).nodes, 1);

    f.set_query(Some("no-existe-nunca".into()));
    assert_eq!(f.visible_counts(&m).nodes, 0);
}
