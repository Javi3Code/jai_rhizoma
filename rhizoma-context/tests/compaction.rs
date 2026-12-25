//! Structure-aware compaction: the deterministic-mode parity pin, the
//! `TAU_SOFT`/`TAU_HARD` ladder, gist replacement, pruning and bi-temporal
//! retraction records.

mod common;

use common::*;
use rhizoma_context::*;
use rhizoma_domain::{ConflictVerdict, RelationKind};

fn unbounded_usage(items: &[ContextItem]) -> usize {
    build_context(items, TokenBudget::new(TokenBudget::UNBOUNDED)).tokens_used
}

fn config(mode: CompactionMode) -> CompactionConfig {
    CompactionConfig {
        mode,
        ..CompactionConfig::default()
    }
}

/// Two tagged episodes of the same slug group: 14 tokens each (28 together).
fn episode_pair() -> Vec<ContextItem> {
    vec![
        episode(
            "ep-1",
            "E1",
            "alpha alpha beta gamma delta epsilon",
            &["deploy ops"],
        ),
        episode(
            "ep-2",
            "E2",
            "alpha beta gamma delta epsilon zeta",
            &["deploy ops"],
        ),
    ]
}

#[test]
fn constants_are_the_documented_priors() {
    assert_eq!(TAU_SOFT, 0.9);
    assert_eq!(TAU_HARD, 1.0);
    assert_eq!(DEFAULT_COMPACTABLE_KINDS, ["episode"]);
}

#[test]
fn mode_parses_only_the_two_documented_names() {
    assert_eq!(
        CompactionMode::parse("deterministic").expect("parses"),
        CompactionMode::Deterministic
    );
    assert_eq!(
        CompactionMode::parse("structure_aware").expect("parses"),
        CompactionMode::StructureAware
    );
    let error = CompactionMode::parse("fancy").expect_err("refuses");
    assert!(
        error
            .to_string()
            .contains("compact_context mode must be 'deterministic' or 'structure_aware'")
    );
}

#[test]
fn deterministic_mode_is_byte_identical_to_plain_packing() {
    let items = episode_pair();
    let budget = TokenBudget::new(28);
    let plain = build_context(&items, budget);
    let compacted =
        compact_context(&items, budget, &config(CompactionMode::Deterministic)).expect("compacts");
    assert_eq!(compacted.mode, CompactionMode::Deterministic);
    assert_eq!(compacted.bundle, plain);
    assert_eq!(compacted.compaction, CompactionRecord::empty(0));
    assert!(compacted.compaction.summarised.is_empty());
    assert!(compacted.compaction.pruned.is_empty());
    assert!(compacted.compaction.retracted.is_empty());
}

#[test]
fn deterministic_mode_never_runs_the_ladder() {
    let items = episode_pair();
    let budget = TokenBudget::new(unbounded_usage(&items));
    let compacted =
        compact_context(&items, budget, &config(CompactionMode::Deterministic)).expect("compacts");
    assert_eq!(compacted.compaction.level, 0);
    assert!(compacted.compaction.summarised.is_empty());
    assert_eq!(compacted.bundle.items.len(), 2);
}

#[test]
fn level_zero_when_usage_is_within_the_soft_threshold() {
    let items = episode_pair();
    let usage = unbounded_usage(&items);
    let budget = TokenBudget::new(usage * 2);
    let compacted =
        compact_context(&items, budget, &config(CompactionMode::StructureAware)).expect("compacts");
    assert_eq!(compacted.compaction.level, 0);
    assert!(compacted.compaction.summarised.is_empty());
    assert!(compacted.compaction.pruned.is_empty());
    assert_eq!(compacted.bundle.items.len(), 2);
    assert_eq!(compacted.bundle.tokens_used, usage);
}

#[test]
fn level_one_replaces_compactable_episodes_with_the_derived_gist() {
    let items = episode_pair();
    let usage = unbounded_usage(&items);
    let budget = TokenBudget::new(usage);
    let compacted =
        compact_context(&items, budget, &config(CompactionMode::StructureAware)).expect("compacts");
    assert_eq!(compacted.compaction.level, 1);
    assert_eq!(compacted.compaction.summarised.len(), 1);
    let summary = &compacted.compaction.summarised[0];
    assert_eq!(summary.id, id("schema:deploy-ops"));
    assert_eq!(summary.topic, "deploy ops");
    assert_eq!(summary.gist, "alpha beta gamma delta epsilon zeta");
    assert_eq!(summary.source_ids, vec![id("ep-1"), id("ep-2")]);
    assert_eq!(summary.token_count, 6);
    assert!(compacted.compaction.pruned.is_empty());

    // The two episodes were replaced by the single gist item.
    assert_eq!(compacted.bundle.items.len(), 1);
    let gist = &compacted.bundle.items[0];
    assert_eq!(gist.id, Some(id("schema:deploy-ops")));
    assert_eq!(gist.kind.as_deref(), Some("gist"));
    assert_eq!(gist.content, "alpha beta gamma delta epsilon zeta");
    assert_eq!(gist.source_ids, vec![id("ep-1"), id("ep-2")]);
    assert!(compacted.bundle.tokens_used <= budget.max_tokens());
}

#[test]
fn level_two_prunes_the_compactable_detail_that_does_not_fit() {
    let items = episode_pair();
    let budget = TokenBudget::new(18);
    let compacted =
        compact_context(&items, budget, &config(CompactionMode::StructureAware)).expect("compacts");
    assert_eq!(compacted.compaction.level, 2);
    assert_eq!(compacted.compaction.summarised.len(), 1);
    assert_eq!(compacted.compaction.pruned.len(), 1);
    let pruned = &compacted.compaction.pruned[0];
    assert_eq!(pruned.id, Some(id("schema:deploy-ops")));
    assert_eq!(pruned.kind.as_deref(), Some("gist"));
    assert_eq!(pruned.reason, DropReason::Budget);
    assert_eq!(pruned.source_ids, vec![id("ep-1"), id("ep-2")]);
    assert!(compacted.bundle.items.is_empty());
    assert_eq!(compacted.bundle.text, "");
    assert_eq!(compacted.bundle.tokens_used, 0);
    assert!(compacted.bundle.truncated);
}

#[test]
fn level_two_keeps_protected_items_first() {
    let mut items = episode_pair();
    items.push(plain("keep-this", 0.1));
    let budget = TokenBudget::new(18);
    let compacted =
        compact_context(&items, budget, &config(CompactionMode::StructureAware)).expect("compacts");
    assert_eq!(compacted.compaction.level, 2);
    assert_eq!(compacted.bundle.items.len(), 1);
    assert_eq!(compacted.bundle.items[0].content, "keep-this");
    assert_eq!(compacted.compaction.pruned.len(), 1);
    assert!(compacted.bundle.tokens_used <= budget.max_tokens());
}

#[test]
fn a_pinned_episode_survives_with_full_detail() {
    let items = episode_pair();
    let budget = TokenBudget::new(18);
    let config = CompactionConfig {
        mode: CompactionMode::StructureAware,
        pinned: vec!["ep-1".to_string()],
        ..CompactionConfig::default()
    };
    let compacted = compact_context(&items, budget, &config).expect("compacts");
    assert_eq!(compacted.compaction.level, 2);
    assert!(compacted.compaction.summarised.is_empty());
    assert_eq!(compacted.bundle.items.len(), 1);
    let kept = &compacted.bundle.items[0];
    assert_eq!(kept.id, Some(id("ep-1")));
    assert_eq!(kept.content, "alpha alpha beta gamma delta epsilon");
    assert_eq!(kept.kind.as_deref(), Some("episode"));
    assert_eq!(compacted.compaction.pruned.len(), 1);
    assert_eq!(compacted.compaction.pruned[0].id, Some(id("ep-2")));
}

#[test]
fn canonical_records_are_never_compacted() {
    let canonical = ContextItem::new("canonical body text")
        .with_id(id("schema:existing"))
        .with_kind("episode")
        .with_tags(vec!["deploy ops".to_string()]);
    let mut items = episode_pair();
    items.push(canonical.clone());
    let usage = unbounded_usage(&items);
    let budget = TokenBudget::new(usage);
    let compacted =
        compact_context(&items, budget, &config(CompactionMode::StructureAware)).expect("compacts");
    assert_eq!(compacted.compaction.level, 1);
    assert_eq!(compacted.compaction.summarised.len(), 1);
    assert_eq!(
        compacted.compaction.summarised[0].source_ids,
        vec![id("ep-1"), id("ep-2")]
    );
    let kept = compacted
        .bundle
        .items
        .iter()
        .find(|item| item.id == Some(id("schema:existing")))
        .expect("canonical item survives");
    assert_eq!(kept.content, canonical.content);
}

#[test]
fn a_durable_provenance_source_is_canonical() {
    let knowledge = ContextItem::new("curated fact")
        .with_id(id("fact-1"))
        .with_kind("episode")
        .with_source("knowledge")
        .with_tags(vec!["ops".to_string()]);
    let mut items = episode_pair();
    items.push(knowledge);
    let usage = unbounded_usage(&items);
    let budget = TokenBudget::new(usage);
    let compacted =
        compact_context(&items, budget, &config(CompactionMode::StructureAware)).expect("compacts");
    assert_eq!(compacted.compaction.summarised.len(), 1);
    assert_eq!(
        compacted.compaction.summarised[0].source_ids,
        vec![id("ep-1"), id("ep-2")]
    );
    assert!(
        compacted
            .bundle
            .items
            .iter()
            .any(|item| item.id == Some(id("fact-1")) && item.content == "curated fact")
    );
}

#[test]
fn custom_compactable_kinds_are_gisted() {
    let items = vec![
        ContextItem::new("alpha alpha beta")
            .with_id(id("n-1"))
            .with_title("N1")
            .with_kind("note")
            .with_tags(vec!["ops".to_string()]),
        ContextItem::new("alpha beta gamma")
            .with_id(id("n-2"))
            .with_title("N2")
            .with_kind("note")
            .with_tags(vec!["ops".to_string()]),
    ];
    let usage = unbounded_usage(&items);
    let config = CompactionConfig {
        mode: CompactionMode::StructureAware,
        compactable_kinds: vec!["note".to_string()],
        ..CompactionConfig::default()
    };
    let compacted = compact_context(&items, TokenBudget::new(usage), &config).expect("compacts");
    assert_eq!(compacted.compaction.summarised.len(), 1);
    assert_eq!(compacted.compaction.summarised[0].id, id("schema:ops"));
}

#[test]
fn the_kind_is_read_from_kind_then_layer_and_never_guessed() {
    let items = vec![
        ContextItem::new("alpha alpha beta")
            .with_id(id("l-1"))
            .with_title("L1")
            .with_layer(" Episode ")
            .with_tags(vec!["ops".to_string()]),
        ContextItem::new("alpha beta gamma")
            .with_id(id("l-2"))
            .with_title("L2")
            .with_layer("episode")
            .with_tags(vec!["ops".to_string()]),
    ];
    let usage = unbounded_usage(&items);
    let compacted = compact_context(
        &items,
        TokenBudget::new(usage),
        &config(CompactionMode::StructureAware),
    )
    .expect("compacts");
    assert_eq!(compacted.compaction.summarised.len(), 1);
    assert_eq!(compacted.compaction.summarised[0].id, id("schema:ops"));
}

#[test]
fn an_item_declaring_no_kind_is_protected() {
    let items = vec![
        item("p-1", "P1", "alpha alpha beta", 0.5).with_tags(vec!["ops".to_string()]),
        item("p-2", "P2", "alpha beta gamma", 0.5).with_tags(vec!["ops".to_string()]),
    ];
    let usage = unbounded_usage(&items);
    let compacted = compact_context(
        &items,
        TokenBudget::new(usage),
        &config(CompactionMode::StructureAware),
    )
    .expect("compacts");
    assert!(compacted.compaction.summarised.is_empty());
    assert_eq!(compacted.bundle.items.len(), 2);
}

#[test]
fn untagged_and_singleton_episodes_are_not_gisted() {
    let items = vec![
        episode("ep-1", "E1", "alpha alpha beta", &[]),
        episode("ep-2", "E2", "alpha beta gamma", &["solo"]),
    ];
    let usage = unbounded_usage(&items);
    let compacted = compact_context(
        &items,
        TokenBudget::new(usage),
        &config(CompactionMode::StructureAware),
    )
    .expect("compacts");
    assert!(compacted.compaction.summarised.is_empty());
    assert_eq!(compacted.bundle.items.len(), 2);
}

#[test]
fn contradictory_items_are_retracted_not_deleted() {
    let items = vec![
        item("a", "", "el servicio usa solo python", 0.5).with_timestamp_ms(1_000),
        item("b", "", "el servicio usa solo rust", 0.5).with_timestamp_ms(2_000),
    ];
    let compacted = compact_context(
        &items,
        TokenBudget::new(1_000),
        &config(CompactionMode::StructureAware),
    )
    .expect("compacts");
    assert_eq!(compacted.compaction.level, 0);
    assert_eq!(compacted.compaction.retracted.len(), 1);
    let entry = &compacted.compaction.retracted[0];
    assert_eq!(entry.id, id("a"));
    assert_eq!(entry.kind, ConflictVerdict::Contradiction);
    assert_eq!(entry.relation, Some(RelationKind::Contradicts));
    assert_eq!(entry.superseded_by, id("b"));
    assert_eq!(entry.weight, 1.0);
    assert_eq!(entry.valid_at_ms, Some(1_000));
    assert_eq!(entry.invalid_at_ms, Some(2_000));
    // Recorded, never deleted.
    assert_eq!(compacted.bundle.items.len(), 2);
}

#[test]
fn a_later_created_at_with_differing_values_reads_as_a_temporal_change() {
    let items = vec![
        item("a", "", "el servicio usa python", 0.5).with_timestamp_ms(1_000),
        item("b", "", "el servicio usa rust", 0.5).with_timestamp_ms(2_000),
    ];
    let compacted = compact_context(
        &items,
        TokenBudget::new(1_000),
        &config(CompactionMode::StructureAware),
    )
    .expect("compacts");
    assert_eq!(compacted.compaction.retracted.len(), 1);
    let entry = &compacted.compaction.retracted[0];
    assert_eq!(entry.id, id("a"));
    assert_eq!(entry.kind, ConflictVerdict::TemporalChange);
    assert_eq!(entry.relation, Some(RelationKind::Supersedes));
    assert_eq!(entry.weight, 1.0);
}

#[test]
fn the_last_binding_decision_for_an_id_wins() {
    let items = vec![
        item("a", "", "el servicio usa solo python", 0.5).with_timestamp_ms(1_000),
        item("b", "", "el servicio usa solo rust", 0.5).with_timestamp_ms(2_000),
        item("c", "", "el servicio usa solo rust", 0.5).with_timestamp_ms(3_000),
    ];
    let compacted = compact_context(
        &items,
        TokenBudget::new(1_000),
        &config(CompactionMode::StructureAware),
    )
    .expect("compacts");
    assert_eq!(compacted.compaction.retracted.len(), 1);
    assert_eq!(compacted.compaction.retracted[0].id, id("a"));
    assert_eq!(compacted.compaction.retracted[0].superseded_by, id("c"));
}

#[test]
fn items_without_a_readable_predicate_are_never_retracted() {
    let items = vec![
        item("a", "", "just some notes", 0.5).with_timestamp_ms(1_000),
        item("b", "", "other notes entirely", 0.5).with_timestamp_ms(2_000),
    ];
    let compacted = compact_context(
        &items,
        TokenBudget::new(1_000),
        &config(CompactionMode::StructureAware),
    )
    .expect("compacts");
    assert!(compacted.compaction.retracted.is_empty());
}

#[test]
fn a_zero_budget_reports_everything_dropped_with_reason_budget() {
    let items = episode_pair();
    let compacted = compact_context(
        &items,
        TokenBudget::new(0),
        &config(CompactionMode::StructureAware),
    )
    .expect("compacts");
    assert_eq!(compacted.compaction.level, 0);
    assert!(compacted.compaction.summarised.is_empty());
    assert!(compacted.compaction.pruned.is_empty());
    assert_eq!(compacted.bundle.dropped.len(), 2);
    assert!(
        compacted
            .bundle
            .dropped
            .iter()
            .all(|dropped| dropped.reason == DropReason::Budget)
    );
    assert_eq!(compacted.bundle.tokens_used, 0);
    assert_eq!(compacted.bundle.text, "");
    assert!(compacted.bundle.truncated);
}

#[test]
fn a_zero_budget_still_computes_the_retraction_record() {
    let items = vec![
        item("a", "", "el servicio usa solo python", 0.5).with_timestamp_ms(1_000),
        item("b", "", "el servicio usa solo rust", 0.5).with_timestamp_ms(2_000),
    ];
    let compacted = compact_context(
        &items,
        TokenBudget::new(0),
        &config(CompactionMode::StructureAware),
    )
    .expect("compacts");
    assert_eq!(compacted.compaction.retracted.len(), 1);
}

#[test]
fn identical_input_produces_byte_identical_json() {
    let items = episode_pair();
    let budget = TokenBudget::new(18);
    let config = config(CompactionMode::StructureAware);
    let first = compact_context(&items, budget, &config).expect("compacts");
    let second = compact_context(&items, budget, &config).expect("compacts");
    assert_eq!(first, second);
    assert_eq!(
        serde_json::to_string(&first).expect("serializes"),
        serde_json::to_string(&second).expect("serializes")
    );
}

#[test]
fn empty_compactable_kinds_and_pinned_entries_are_refused() {
    let items = episode_pair();
    let bad_kinds = CompactionConfig {
        mode: CompactionMode::StructureAware,
        compactable_kinds: vec!["episode".to_string(), " ".to_string()],
        ..CompactionConfig::default()
    };
    let error = compact_context(&items, TokenBudget::new(10), &bad_kinds).expect_err("refuses");
    assert!(
        error
            .to_string()
            .contains("compactable_kinds must be a sequence of non-empty strings")
    );

    let bad_pinned = CompactionConfig {
        mode: CompactionMode::StructureAware,
        pinned: vec!["".to_string()],
        ..CompactionConfig::default()
    };
    let error = compact_context(&items, TokenBudget::new(10), &bad_pinned).expect_err("refuses");
    assert!(
        error
            .to_string()
            .contains("pinned must be a sequence of non-empty strings")
    );
}

#[test]
fn the_ladder_never_exceeds_the_budget_without_pinned_items() {
    let items = episode_pair();
    for budget in 1..40 {
        let compacted = compact_context(
            &items,
            TokenBudget::new(budget),
            &config(CompactionMode::StructureAware),
        )
        .expect("compacts");
        assert!(
            compacted.bundle.tokens_used <= budget,
            "used {} exceeds budget {budget}",
            compacted.bundle.tokens_used
        );
    }
}
