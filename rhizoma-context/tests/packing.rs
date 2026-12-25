//! Budgeted context assembly: the audited `context_builder` contract plus the
//! pinned-item floor and the explicit budget accounting.

mod common;

use common::*;
use rhizoma_context::*;
use rhizoma_domain::DegradedReason;
use rhizoma_retrieval::{SearchHit, Tier};

struct WordCounter;

impl TokenCounter for WordCounter {
    fn count(&self, text: &str) -> usize {
        text.split_whitespace().count()
    }
}

fn hit(id_raw: &str, title: &str, content: &str, hybrid_score: f64) -> SearchHit {
    SearchHit {
        id: id(id_raw),
        title: title.to_string(),
        content: content.to_string(),
        keyword_score: 0.5,
        semantic_score: 0.0,
        rerank_score: 0.0,
        fusion_score: 0.4,
        hybrid_score,
        provider: "keyword".to_string(),
        tier: Tier::Soft,
        degraded_reason: Some(DegradedReason::NoSemanticProvider),
    }
}

#[test]
fn estimate_tokens_is_the_documented_heuristic() {
    assert_eq!(estimate_tokens(""), 0);
    assert_eq!(estimate_tokens("a"), 1);
    assert_eq!(estimate_tokens("abcd"), 1);
    assert_eq!(estimate_tokens("abcde"), 2);
    assert_eq!(estimate_tokens("hello world!"), 3);
    assert_eq!(estimate_tokens(&"x".repeat(8)), 2);
    assert_eq!(HeuristicTokenCounter.count("hello world!"), 3);
}

#[test]
fn empty_input_yields_empty_bundle() {
    let bundle = build_context(&[], TokenBudget::new(100));
    assert_eq!(bundle.text, "");
    assert!(bundle.items.is_empty());
    assert!(bundle.dropped.is_empty());
    assert_eq!(bundle.tokens_used, 0);
    assert_eq!(bundle.max_tokens, 100);
    assert!(!bundle.truncated);
    assert!(!bundle.over_budget());
    assert!(bundle.is_empty());
    assert_eq!(
        bundle.accounting(),
        BudgetAccounting {
            used: 0,
            limit: 100,
            dropped: 0,
            truncated: false,
        }
    );
}

#[test]
fn zero_budget_drops_every_item_with_reason_budget() {
    let items = vec![plain("aaaa", 0.9), plain("bbbb", 0.5)];
    let bundle = build_context(&items, TokenBudget::new(0));
    assert_eq!(bundle.text, "");
    assert!(bundle.items.is_empty());
    assert_eq!(bundle.dropped.len(), 2);
    assert!(bundle.dropped.iter().all(|d| d.reason == DropReason::Budget));
    assert_eq!(bundle.dropped[0].item.content, "aaaa");
    assert_eq!(bundle.dropped[1].item.content, "bbbb");
    assert_eq!(bundle.tokens_used, 0);
    assert!(bundle.truncated);
    assert_eq!(bundle.accounting().dropped, 2);
}

#[test]
fn priority_order_is_score_desc() {
    let items = vec![
        item("a", "", "aaa", 0.2),
        item("b", "", "bbb", 0.9),
        item("c", "", "ccc", 0.5),
    ];
    let bundle = build_context(&items, TokenBudget::new(1000));
    let ids: Vec<String> = bundle
        .items
        .iter()
        .map(|i| i.id.as_ref().expect("id").to_string())
        .collect();
    assert_eq!(ids, vec!["b", "c", "a"]);
}

#[test]
fn priority_order_trust_tiebreak() {
    let items = vec![
        item("a", "", "aaa", 0.5).with_trust(0.1),
        item("b", "", "bbb", 0.5).with_trust(0.9),
    ];
    let bundle = build_context(&items, TokenBudget::new(1000));
    let ids: Vec<String> = bundle
        .items
        .iter()
        .map(|i| i.id.as_ref().expect("id").to_string())
        .collect();
    assert_eq!(ids, vec!["b", "a"]);
}

#[test]
fn priority_order_recency_tiebreak() {
    let items = vec![
        item("a", "", "aaa", 0.5).with_timestamp_ms(1_000),
        item("b", "", "bbb", 0.5).with_timestamp_ms(2_000),
    ];
    let bundle = build_context(&items, TokenBudget::new(1000));
    let ids: Vec<String> = bundle
        .items
        .iter()
        .map(|i| i.id.as_ref().expect("id").to_string())
        .collect();
    assert_eq!(ids, vec!["b", "a"]);
}

#[test]
fn priority_order_index_tiebreak_is_deterministic() {
    let items = vec![
        item("a", "", "aaa", 0.5),
        item("b", "", "bbb", 0.5),
        item("c", "", "ccc", 0.5),
    ];
    let bundle = build_context(&items, TokenBudget::new(1000));
    let ids: Vec<String> = bundle
        .items
        .iter()
        .map(|i| i.id.as_ref().expect("id").to_string())
        .collect();
    assert_eq!(ids, vec!["a", "b", "c"]);
}

#[test]
fn a_non_finite_score_sorts_as_zero() {
    let items = vec![
        plain("aaa", f64::NAN),
        plain("bbb", 0.0001),
    ];
    let bundle = build_context(&items, TokenBudget::new(1000));
    assert_eq!(bundle.items[0].content, "bbb");
    assert_eq!(bundle.items[1].content, "aaa");
}

#[test]
fn strict_budget_exact_fit_and_one_less() {
    let items = vec![plain("aaaa", 1.0), plain("bbbbbbbb", 0.9)];

    let exact = build_context(&items, TokenBudget::new(3));
    assert_eq!(exact.items.len(), 2);
    assert_eq!(exact.tokens_used, 3);
    assert!(!exact.truncated);

    let tight = build_context(&items, TokenBudget::new(2));
    assert_eq!(tight.items.len(), 1);
    assert_eq!(tight.items[0].content, "aaaa");
    assert_eq!(tight.tokens_used, 1);
    assert_eq!(tight.dropped.len(), 1);
    assert_eq!(tight.dropped[0].reason, DropReason::Budget);
    assert!(tight.truncated);
}

#[test]
fn skipped_larger_then_smaller_fits() {
    let items = vec![
        plain("aaaaaaaaaaaa", 1.0), // 12 chars -> 3 tokens
        plain("bbbb", 0.5),         // 4 chars -> 1 token
    ];
    let bundle = build_context(&items, TokenBudget::new(2));
    assert_eq!(bundle.items.len(), 1);
    assert_eq!(bundle.items[0].content, "bbbb");
    assert_eq!(bundle.tokens_used, 1);
    assert_eq!(bundle.dropped.len(), 1);
    assert_eq!(bundle.dropped[0].item.content, "aaaaaaaaaaaa");
    assert_eq!(bundle.dropped[0].reason, DropReason::Budget);
    assert!(bundle.truncated);
}

#[test]
fn tokens_used_never_exceeds_the_budget_without_pinned_items() {
    let items: Vec<ContextItem> = (0..8)
        .map(|index| plain(&"x".repeat(10 + index * 3), 1.0 - index as f64 * 0.1))
        .collect();
    for budget in 0..40 {
        let bundle = build_context(&items, TokenBudget::new(budget));
        assert!(
            bundle.tokens_used <= budget,
            "used {} exceeds budget {budget}",
            bundle.tokens_used
        );
    }
}

#[test]
fn dedup_by_id_keeps_the_first_by_priority() {
    let items = vec![
        item("a", "", "low", 0.1),
        item("a", "", "high", 0.9),
    ];
    let bundle = build_context(&items, TokenBudget::new(1000));
    assert_eq!(bundle.items.len(), 1);
    assert_eq!(bundle.items[0].content, "high");
    assert_eq!(bundle.dropped.len(), 1);
    assert_eq!(bundle.dropped[0].reason, DropReason::Duplicate);
    assert_eq!(bundle.dropped[0].item.content, "low");
    assert!(bundle.truncated);
}

#[test]
fn dedup_by_normalized_content() {
    let items = vec![
        item("a", "", "Hello   World", 0.9),
        item("b", "", "  hello world ", 0.1),
    ];
    let bundle = build_context(&items, TokenBudget::new(1000));
    assert_eq!(bundle.items.len(), 1);
    assert_eq!(bundle.items[0].content, "Hello   World");
    assert_eq!(bundle.dropped.len(), 1);
    assert_eq!(bundle.dropped[0].item.id, Some(id("b")));
    assert_eq!(bundle.dropped[0].reason, DropReason::Duplicate);
}

#[test]
fn blank_content_is_not_deduped() {
    let items = vec![item("a", "", "", 0.9), item("b", "", "   ", 0.5)];
    let bundle = build_context(&items, TokenBudget::new(1000));
    assert_eq!(bundle.items.len(), 2);
    assert!(bundle.dropped.is_empty());
}

#[test]
fn a_custom_token_counter_is_charged_for_each_section() {
    let items = vec![
        item("a", "T", "one two three", 0.9),
        item("b", "", "four", 0.1),
    ];
    let bundle = build_context_with(
        &items,
        TokenBudget::new(100),
        &WordCounter,
        &PackConfig::default(),
    );
    // "Title: T\nID: a\none two three" -> 7 words; "ID: b\nfour" -> 3 words.
    assert_eq!(bundle.tokens_used, 10);

    let tight = build_context_with(
        &items,
        TokenBudget::new(5),
        &WordCounter,
        &PackConfig::default(),
    );
    assert_eq!(tight.items.len(), 1);
    assert_eq!(tight.items[0].content, "four");
    assert_eq!(tight.tokens_used, 3);
    assert_eq!(tight.dropped.len(), 1);
}

#[test]
fn rendering_carries_title_and_id() {
    let item = item("doc:1", "Deploy", "Use blue-green.", 1.0);
    let bundle = build_context(std::slice::from_ref(&item), TokenBudget::new(100));
    assert_eq!(bundle.text, "Title: Deploy\nID: doc:1\nUse blue-green.");
    assert_eq!(
        render_section(&item, true),
        "Title: Deploy\nID: doc:1\nUse blue-green."
    );
    assert_eq!(
        render_section(&item, false),
        "Title: Deploy\nUse blue-green."
    );
}

#[test]
fn rendering_omits_missing_title_and_id() {
    let no_title = ContextItem::new("Body").with_id(id("doc:2"));
    assert_eq!(render_section(&no_title, true), "ID: doc:2\nBody");

    let bare = ContextItem::new("Body");
    assert_eq!(render_section(&bare, true), "Body");
}

#[test]
fn include_ids_false_omits_the_id_line() {
    let items = vec![item("doc:1", "Deploy", "Body", 1.0)];
    let bundle = build_context_with(
        &items,
        TokenBudget::new(100),
        &HeuristicTokenCounter,
        &PackConfig { include_ids: false },
    );
    assert_eq!(bundle.text, "Title: Deploy\nBody");
}

#[test]
fn sections_are_joined_by_a_blank_line() {
    let items = vec![item("a", "", "one", 0.9), item("b", "", "two", 0.1)];
    let bundle = build_context(&items, TokenBudget::new(100));
    assert_eq!(bundle.text, "ID: a\none\n\nID: b\ntwo");
}

#[test]
fn item_token_share_is_the_charged_section_cost() {
    let item = item("doc:1", "Deploy", "Use blue-green.", 1.0);
    let section = render_section(&item, true);
    assert_eq!(
        item_token_share(&item, true, &HeuristicTokenCounter),
        estimate_tokens(&section)
    );
    assert_eq!(
        item_token_share(&item, false, &HeuristicTokenCounter),
        estimate_tokens(&render_section(&item, false))
    );
}

#[test]
fn pinned_items_are_never_dropped() {
    let items = vec![
        plain("xxxxxxxx", 1.0),                        // 8 chars -> 2 tokens
        plain("pppp", 0.0).with_pinned(true),          // 4 chars -> 1 token
    ];
    let bundle = build_context(&items, TokenBudget::new(1));
    assert_eq!(bundle.items.len(), 1);
    assert!(bundle.items[0].pinned);
    assert_eq!(bundle.items[0].content, "pppp");
    assert_eq!(bundle.tokens_used, 1);
    assert_eq!(bundle.dropped.len(), 1);
    assert_eq!(bundle.dropped[0].item.content, "xxxxxxxx");
}

#[test]
fn pinned_items_reserve_the_budget_before_higher_scoring_items() {
    let items = vec![
        plain("xxxxxxxxxxxx", 1.0),               // 12 chars -> 3 tokens
        plain("pppppppp", 0.1).with_pinned(true), // 8 chars -> 2 tokens
    ];
    let bundle = build_context(&items, TokenBudget::new(2));
    assert_eq!(bundle.items.len(), 1);
    assert_eq!(bundle.items[0].content, "pppppppp");
    assert_eq!(bundle.tokens_used, 2);
    assert!(!bundle.over_budget());
}

#[test]
fn output_order_stays_the_audited_priority_order_with_pinned_items() {
    let items = vec![
        plain("pppp", 0.1).with_pinned(true),
        plain("hhhh", 0.9),
    ];
    let bundle = build_context(&items, TokenBudget::new(100));
    assert_eq!(bundle.items.len(), 2);
    assert_eq!(bundle.items[0].content, "hhhh");
    assert_eq!(bundle.items[1].content, "pppp");
}

#[test]
fn pinned_items_over_budget_are_kept_and_marked() {
    let items = vec![plain(&"p".repeat(40), 0.0).with_pinned(true)]; // 10 tokens
    let bundle = build_context(&items, TokenBudget::new(5));
    assert_eq!(bundle.items.len(), 1);
    assert_eq!(bundle.tokens_used, 10);
    assert!(bundle.over_budget());
    assert!(bundle.truncated);
    assert!(bundle.dropped.is_empty());
}

#[test]
fn pinned_floor_reports_the_reserved_pinned_cost() {
    let items = vec![
        plain("pppp", 0.1).with_pinned(true), // 1 token
        plain("qqqqqqqq", 0.2).with_pinned(true), // 2 tokens
        plain("unpinned", 0.9),
    ];
    let floor = pinned_floor(&items, &HeuristicTokenCounter, &PackConfig::default());
    assert_eq!(floor, 3);
    let none = vec![plain("unpinned", 0.9)];
    assert_eq!(
        pinned_floor(&none, &HeuristicTokenCounter, &PackConfig::default()),
        0
    );
}

#[test]
fn pinned_floor_dedups_by_id() {
    let items = vec![
        item("a", "", "xxxx", 0.1).with_pinned(true),
        item("a", "", "yyyy", 0.2).with_pinned(true),
    ];
    // The higher-scoring duplicate (content "yyyy") wins the dedup:
    // "ID: a\nyyyy" -> 3 tokens.
    assert_eq!(
        pinned_floor(&items, &HeuristicTokenCounter, &PackConfig::default()),
        3
    );
    let bundle = build_context(&items, TokenBudget::new(100));
    assert_eq!(bundle.items.len(), 1);
    assert_eq!(bundle.items[0].content, "yyyy");
}

#[test]
fn truncated_marks_duplicates_and_budget_drops_alike() {
    let dup = vec![item("a", "", "same", 0.9), item("a", "", "same", 0.1)];
    let bundle = build_context(&dup, TokenBudget::new(100));
    assert!(bundle.truncated);
    assert_eq!(bundle.accounting().used, bundle.tokens_used);
    assert_eq!(bundle.accounting().dropped, bundle.dropped.len());
    assert!(bundle.accounting().truncated);

    let clean = vec![item("a", "", "same", 0.9)];
    let bundle = build_context(&clean, TokenBudget::new(100));
    assert!(!bundle.truncated);
    assert!(bundle.dropped.is_empty());
}

#[test]
fn search_hits_convert_with_hybrid_score_and_keep_identity() {
    let row = hit("doc:1", "Deploy", "Use blue-green.", 0.75);
    let converted = ContextItem::from_hit(&row);
    assert_eq!(converted.id, Some(id("doc:1")));
    assert_eq!(converted.title, "Deploy");
    assert_eq!(converted.content, "Use blue-green.");
    assert_eq!(converted.score, 0.75);
    assert_eq!(converted.trust, 0.0);
    assert_eq!(converted.timestamp_ms, None);
    assert!(!converted.pinned);
    assert_eq!(ContextItem::from(row), converted);
}

#[test]
fn build_context_from_hits_packs_ranked_hits() {
    let hits = vec![
        hit("doc:1", "", "low", 0.2),
        hit("doc:2", "", "high", 0.9),
    ];
    let bundle = build_context_from_hits(&hits, TokenBudget::new(100));
    let ids: Vec<String> = bundle
        .items
        .iter()
        .map(|i| i.id.as_ref().expect("id").to_string())
        .collect();
    assert_eq!(ids, vec!["doc:2", "doc:1"]);
    // "ID: doc:2\nhigh" -> 4 tokens, "ID: doc:1\nlow" -> 4 tokens.
    assert_eq!(bundle.tokens_used, 8);
}

#[test]
fn a_bundle_is_deterministic_and_serializes_deterministically() {
    let items = vec![
        item("a", "T", "alpha", 0.5),
        item("b", "", "beta", 0.5).with_pinned(true),
    ];
    let first = build_context(&items, TokenBudget::new(100));
    let second = build_context(&items, TokenBudget::new(100));
    assert_eq!(first, second);
    assert_eq!(
        serde_json::to_string(&first).expect("serializes"),
        serde_json::to_string(&second).expect("serializes")
    );
}
