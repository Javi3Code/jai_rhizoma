//! Property tests: the budget is never exceeded beyond the pinned floor,
//! packing is deterministic and the compaction ladder respects the budget.

mod common;

use common::*;
use proptest::prelude::*;
use rhizoma_context::*;
use std::collections::BTreeSet;

#[derive(Debug, Clone)]
struct RawItem {
    slot: usize,
    len: usize,
    score: f64,
    trust: f64,
    timestamp: i64,
    pinned: bool,
}

fn raw_item() -> impl Strategy<Value = RawItem> {
    (
        0usize..4,
        0usize..30,
        prop::num::f64::POSITIVE,
        0.0f64..1.0,
        0i64..1_000,
        any::<bool>(),
    )
        .prop_map(|(slot, len, score, trust, timestamp, pinned)| RawItem {
            slot,
            len,
            score: if score.is_finite() { score % 1.0 } else { 0.0 },
            trust,
            timestamp,
            pinned,
        })
}

fn items_strategy() -> impl Strategy<Value = Vec<ContextItem>> {
    prop::collection::vec(raw_item(), 0..10).prop_map(|raws| {
        raws.into_iter()
            .enumerate()
            .map(|(index, raw)| {
                // The unique index in the content keeps content dedup out of
                // the pinned-preservation property; ids come from a small pool
                // so id dedup is exercised; even items are gist-eligible
                // episodes so the compaction ladder is exercised too.
                let item = ContextItem::new(format!("{}{index}", "c".repeat(raw.len)))
                    .with_id(id(&format!("doc-{}", raw.slot)))
                    .with_title(format!("T{index}"))
                    .with_score(raw.score)
                    .with_trust(raw.trust)
                    .with_timestamp_ms(raw.timestamp)
                    .with_pinned(raw.pinned);
                if index % 2 == 0 {
                    item.with_kind("episode")
                        .with_tags(vec!["ops".to_string()])
                } else {
                    item
                }
            })
            .collect()
    })
}

fn pinned_ids(items: &[ContextItem]) -> BTreeSet<String> {
    items
        .iter()
        .filter(|item| item.pinned)
        .filter_map(|item| item.id.as_ref().map(ToString::to_string))
        .collect()
}

proptest! {
    #[test]
    fn budget_is_never_exceeded_and_packing_is_deterministic(
        items in items_strategy(),
        budget in 0usize..90,
    ) {
        let token_budget = TokenBudget::new(budget);
        let first = build_context(&items, token_budget);
        let second = build_context(&items, token_budget);

        // Determinism: identical input, identical bundle and identical bytes.
        prop_assert_eq!(&first, &second);
        prop_assert_eq!(
            serde_json::to_string(&first).expect("serializes"),
            serde_json::to_string(&second).expect("serializes")
        );

        // Every candidate is accounted for, exactly once.
        prop_assert_eq!(first.items.len() + first.dropped.len(), items.len());

        // Accounting mirrors the bundle.
        let accounting = first.accounting();
        prop_assert_eq!(accounting.used, first.tokens_used);
        prop_assert_eq!(accounting.limit, budget);
        prop_assert_eq!(accounting.dropped, first.dropped.len());
        prop_assert_eq!(accounting.truncated, first.truncated);

        // The budget is a strict ceiling; the only allowed overrun is the
        // pinned floor, and only when the pinned set alone exceeds the budget.
        let floor = pinned_floor(&items, &HeuristicTokenCounter, &PackConfig::default());
        prop_assert!(
            first.tokens_used <= budget.max(floor),
            "used {} exceeds max(budget {}, floor {})",
            first.tokens_used,
            budget,
            floor
        );
        if floor <= budget {
            prop_assert!(
                first.tokens_used <= budget,
                "used {} exceeds budget {budget} with pinned floor {floor}",
                first.tokens_used
            );
        }

        // Pinned items are never dropped.
        prop_assert_eq!(pinned_ids(&first.items), pinned_ids(&items));
    }

    #[test]
    fn compaction_respects_the_budget_and_is_deterministic(
        items in items_strategy(),
        budget in 0usize..60,
    ) {
        let config = CompactionConfig {
            mode: CompactionMode::StructureAware,
            compactable_kinds: vec!["episode".to_string()],
            pinned: Vec::new(),
            now_ms: None,
            include_ids: true,
        };
        let token_budget = TokenBudget::new(budget);
        let first = compact_context(&items, token_budget, &config).expect("compacts");
        let second = compact_context(&items, token_budget, &config).expect("compacts");

        prop_assert_eq!(&first, &second);
        prop_assert_eq!(
            serde_json::to_string(&first).expect("serializes"),
            serde_json::to_string(&second).expect("serializes")
        );
        prop_assert!(first.compaction.level <= 2);

        let floor = pinned_floor(&items, &HeuristicTokenCounter, &PackConfig::default());
        prop_assert!(
            first.bundle.tokens_used <= budget.max(floor),
            "used {} exceeds max(budget {}, floor {})",
            first.bundle.tokens_used,
            budget,
            floor
        );
        if floor <= budget {
            prop_assert!(
                first.bundle.tokens_used <= budget,
                "used {} exceeds budget {budget} with pinned floor {floor}",
                first.bundle.tokens_used
            );
        }
    }
}
