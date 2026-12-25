//! Property tests: provenance preservation, determinism and no data loss.

mod common;

use common::*;
use proptest::prelude::*;
use rhizoma_consolidation::{
    CONSOLIDATED_TAG, DERIVES_FROM_KEY, Verdict, classify_records, propose_merges,
};
use rhizoma_domain::{Clock, MemoryRecord, MemoryRepository, MemoryStatus};

fn content_pool() -> impl Strategy<Value = String> {
    prop_oneof![
        Just("deploy pipeline uses python builds artifacts".to_string()),
        Just("deploy pipeline uses python builds artifacts nightly".to_string()),
        Just("the cache warms on boot at noon".to_string()),
        Just("the queue drains every minute now".to_string()),
        Just("alpha beta gamma".to_string()),
        Just("omega sigma delta".to_string()),
    ]
}

#[derive(Debug, Clone)]
struct RawRecord {
    content: String,
    importance: f64,
    tag: Option<String>,
    entity: Option<String>,
}

fn raw_record() -> impl Strategy<Value = RawRecord> {
    (
        content_pool(),
        0.1f64..0.9,
        prop::option::of(prop_oneof![
            Just("deploy".to_string()),
            Just("ops".to_string()),
            Just("cache".to_string())
        ]),
        prop::option::of(prop_oneof![
            Just("person:ada".to_string()),
            Just("project:x".to_string())
        ]),
    )
        .prop_map(|(content, importance, tag, entity)| RawRecord {
            content,
            importance,
            tag,
            entity,
        })
}

fn build_records(raws: &[RawRecord]) -> Vec<MemoryRecord> {
    raws.iter()
        .enumerate()
        .map(|(index, raw)| {
            let mut record = with_importance(
                semantic_record(
                    &format!("rec-{index:02}"),
                    &raw.content,
                    "agent:ada",
                    1_000 * (index as i64 + 1),
                ),
                raw.importance,
            );
            if let Some(tag) = &raw.tag {
                record.tags.insert(tag.clone());
            }
            if let Some(entity) = &raw.entity {
                record
                    .entities
                    .insert(rhizoma_domain::EntityKey::new(entity.clone()).expect("entity"));
            }
            record.validate().expect("valid record");
            record
        })
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn merge_preserves_every_source_and_revert_restores_it(raws in prop::collection::vec(raw_record(), 0..6)) {
        let records = build_records(&raws);
        let repository = TestRepository::seeded(&records);
        let clock = StepClock::new(100_000);
        let consolidator = rhizoma_consolidation::Consolidator::new(
            &repository,
            &clock,
            enabled_policy(),
        )
        .expect("valid policy");
        let scope = private_scope("agent:ada");
        let principal = principal("agent:ada");

        let plan = consolidator.propose(&scope, &principal).expect("plan");
        let again = consolidator.propose(&scope, &principal).expect("plan");
        prop_assert_eq!(plan.to_json().expect("json"), again.to_json().expect("json"));
        prop_assert!(plan.verify_id());

        // Every merge proposal keeps every source's content and provenance.
        for proposal in &plan.proposals {
            if let rhizoma_consolidation::Proposal::Merge(merge) = proposal {
                for source in &merge.sources {
                    let record = repository.get(source).expect("get").expect("record exists");
                    prop_assert!(merge.fused_content.contains(record.content.trim()));
                }
                prop_assert!(merge.sources.windows(2).all(|pair| pair[0] < pair[1]));
            }
        }

        let report = consolidator.apply(&plan, &principal).expect("apply");
        prop_assert!(!report.partial);
        prop_assert_eq!(report.important_info_lost, 0);

        // Every absorbed record survives with its content and a Superseded status.
        for proposal in &plan.proposals {
            if let rhizoma_consolidation::Proposal::Merge(merge) = proposal {
                let keep = repository.get(&merge.keep).expect("get").expect("keep exists");
                prop_assert!(keep.tags.contains(CONSOLIDATED_TAG));
                let derives_from = keep
                    .metadata
                    .get(DERIVES_FROM_KEY)
                    .expect("derives_from metadata");
                let listed: Vec<&str> = derives_from
                    .as_array()
                    .expect("array")
                    .iter()
                    .map(|value| value.as_str().expect("string"))
                    .collect();
                let expected: Vec<&str> = merge.sources.iter().map(|id| id.as_str()).collect();
                prop_assert_eq!(listed, expected);
                prop_assert!(merge.absorbed.iter().all(|absorbed| keep.references.contains(absorbed)));
                for absorbed in &merge.absorbed {
                    let record = repository.get(absorbed).expect("get").expect("absorbed exists");
                    prop_assert_eq!(record.status, MemoryStatus::Superseded);
                    let original = records.iter().find(|candidate| &candidate.id == absorbed).expect("source");
                    prop_assert_eq!(&record.content, &original.content);
                }
            }
        }

        // Revert restores every record to its exact previous version.
        clock.advance(50_000);
        let revert = consolidator.revert(&plan.plan_id, &principal).expect("revert");
        prop_assert!(revert.reverted);
        for original in &records {
            let restored = repository.get(&original.id).expect("get").expect("record exists");
            prop_assert!(restored_matches(&restored, original));
        }
    }

    #[test]
    fn contradiction_classification_is_total_and_deterministic(
        earlier_content in content_pool(),
        later_content in content_pool(),
        created_ms in 1_000i64..5_000,
        gap_ms in 1_000i64..5_000,
        close_earlier in any::<bool>(),
        event_time in prop::option::of(0i64..2),
    ) {
        let earlier = semantic_record("rec-a", &earlier_content, "agent:ada", created_ms);
        let earlier = if close_earlier {
            closed_at(earlier, created_ms + gap_ms)
        } else {
            earlier
        };
        let later_created = created_ms + gap_ms + 1_000;
        let later = with_record_time(
            semantic_record("rec-b", &later_content, "agent:ada", later_created),
            later_created,
        );
        let earlier = match event_time {
            Some(0) => with_event_time(earlier, Some(created_ms), Some(created_ms + 500)),
            Some(_) => with_event_time(earlier, Some(created_ms), Some(later_created + 10_000)),
            None => earlier,
        };
        let later = match event_time {
            Some(0) => with_event_time(later, Some(later_created), Some(later_created)),
            Some(_) => with_event_time(later, Some(created_ms + 100), Some(created_ms + 200)),
            None => later,
        };

        let first = classify_records(&earlier, &later, ts(900_000)).expect("classifies");
        let second = classify_records(&earlier, &later, ts(900_000)).expect("classifies");
        prop_assert_eq!(&first, &second);
        prop_assert!(Verdict::ALL.contains(&first.verdict));
        prop_assert!(first.confidence.is_finite());
        prop_assert!((0.0..=1.0).contains(&first.confidence));
        prop_assert!(!first.justification.is_empty());
        prop_assert_eq!(&first.case_id, "case:rec-a->rec-b");
        // Both sources survive inside the record, byte for byte.
        prop_assert_eq!(&first.earlier.content, &earlier_content);
        prop_assert_eq!(&first.later.content, &later_content);
        prop_assert_eq!(first.earlier.bi_temporal, earlier.bi_temporal);
        prop_assert_eq!(first.later.bi_temporal, later.bi_temporal);
    }

    #[test]
    fn merge_proposals_are_permutation_stable(raws in prop::collection::vec(raw_record(), 0..6)) {
        let records = build_records(&raws);
        let forward = propose_merges(&records, &enabled_policy()).expect("proposals");
        let mut reversed = records;
        reversed.reverse();
        let backward = propose_merges(&reversed, &enabled_policy()).expect("proposals");
        prop_assert_eq!(forward, backward);
        // The clock is never read by the pure proposal path: identical input
        // yields identical proposals regardless of when it runs.
        let clock = StepClock::new(123_456);
        prop_assert_eq!(clock.now(), ts(123_456));
    }
}
