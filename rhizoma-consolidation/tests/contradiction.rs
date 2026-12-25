//! Contradiction detection workflow (6.2): closed verdict vocabulary, confidence
//! recording, bi-temporal windows and the labelled-pair table.

mod common;

use common::*;
use rhizoma_consolidation::{
    ConsolidationPolicy, ContradictionPolicy, TemporalClass, Verdict, classify_records,
    classify_temporal_change, detect_claims,
};
use rhizoma_domain::{BiTemporal, MemoryRecord};

fn record(id_raw: &str, content: &str, created_ms: i64) -> MemoryRecord {
    semantic_record(id_raw, content, "agent:ada", created_ms)
}

fn labels() -> Vec<(
    &'static str,
    MemoryRecord,
    MemoryRecord,
    Verdict,
    &'static str,
)> {
    vec![
        (
            "contradiction: exclusive quantifier over overlapping windows",
            record("a1", "el servicio usa python", 1_000),
            record("b1", "el servicio solo usa rust", 2_000),
            Verdict::Contradiction,
            "C1",
        ),
        (
            "contradiction: same object negated",
            record("a2", "el servicio ejecuta backfill", 1_000),
            record("b2", "el servicio no ejecuta backfill", 2_000),
            Verdict::Contradiction,
            "C1",
        ),
        (
            "succession: lexical change marker",
            record("a3", "el usuario usa python", 1_000),
            record("b3", "el usuario ha migrado a rust", 2_000),
            Verdict::Succession,
            "C2",
        ),
        (
            "consistent: same asserted value",
            record("a4", "el servicio usa python", 1_000),
            record("b4", "el servicio usa python", 2_000),
            Verdict::Consistent,
            "C4",
        ),
        (
            "consistent: different subject",
            record("a5", "el servicio usa python", 1_000),
            record("b5", "el cache usa redis", 2_000),
            Verdict::Consistent,
            "C3",
        ),
        (
            "unknown: no lexical predicate over overlapping windows",
            record("a6", "hola mundo", 1_000),
            record("b6", "buenas tardes", 2_000),
            Verdict::Unknown,
            "C5",
        ),
    ]
}

#[test]
fn the_labelled_pair_table_resolves_every_verdict_from_the_closed_vocabulary() {
    for (label, earlier, later, expected_verdict, expected_rule) in labels() {
        let record = classify_records(&earlier, &later, ts(9_000)).expect("classifies");
        assert_eq!(record.verdict, expected_verdict, "{label}");
        assert_eq!(record.rule_id.as_str(), expected_rule, "{label}");
        assert!(
            record.confidence.is_finite() && (0.0..=1.0).contains(&record.confidence),
            "{label}"
        );
        // Both sources survive inside the record, with their windows.
        assert_eq!(record.earlier.id, earlier.id, "{label}");
        assert_eq!(record.earlier.content, earlier.content, "{label}");
        assert_eq!(record.later.id, later.id, "{label}");
        assert_eq!(record.later.content, later.content, "{label}");
        assert_eq!(record.earlier.bi_temporal, earlier.bi_temporal, "{label}");
        assert_eq!(record.later.bi_temporal, later.bi_temporal, "{label}");
        assert!(!record.justification.is_empty(), "{label}");
        assert_eq!(record.recorded_at, ts(9_000), "{label}");
    }
}

#[test]
fn confidence_is_recorded_per_rule() {
    let contradictory = classify_records(
        &record("a1", "el servicio usa python", 1_000),
        &record("b1", "el servicio solo usa rust", 2_000),
        ts(9_000),
    )
    .expect("classifies");
    assert!((contradictory.confidence - 1.0).abs() < 1e-9);
    assert_eq!(contradictory.temporal_class, TemporalClass::Contradiction);

    let unknown = classify_records(
        &record("a6", "hola mundo", 1_000),
        &record("b6", "buenas tardes", 2_000),
        ts(9_000),
    )
    .expect("classifies");
    assert!((unknown.confidence - 0.0).abs() < 1e-9);

    let complementary = classify_records(
        &record("a5", "el servicio usa python", 1_000),
        &record("b5", "el cache usa redis", 2_000),
        ts(9_000),
    )
    .expect("classifies");
    assert!((complementary.confidence - 0.75).abs() < 1e-9);
}

#[test]
fn disjoint_event_times_turn_a_lexical_conflict_into_a_succession() {
    let earlier = with_event_time(
        record("a1", "el servicio usa python", 1_000),
        Some(1_000),
        Some(1_000),
    );
    let later = with_event_time(
        with_record_time(record("b1", "el servicio solo usa rust", 6_000), 6_000),
        Some(5_000),
        Some(5_000),
    );
    let decision = classify_records(&earlier, &later, ts(9_000)).expect("classifies");
    assert_eq!(decision.verdict, Verdict::Succession);
    assert_eq!(decision.temporal_class, TemporalClass::Succession);
    assert_eq!(decision.rule_id.as_str(), "C1");
    assert!((decision.confidence - 1.0).abs() < 1e-9);
    assert_eq!(decision.justification, "temporal_disjoint_event_time");
    assert!(!decision.windows.event_time_overlaps);
}

#[test]
fn a_closed_ordered_window_with_a_past_event_is_a_late_correction() {
    let earlier = with_event_time(
        closed_at(record("a1", "el servicio usa python", 1_000), 5_000),
        Some(1_000),
        Some(6_000),
    );
    let later = with_event_time(
        with_record_time(record("b1", "el servicio solo usa rust", 6_000), 6_000),
        Some(1_500),
        Some(1_500),
    );
    let decision = classify_records(&earlier, &later, ts(9_000)).expect("classifies");
    assert_eq!(decision.verdict, Verdict::Succession);
    assert_eq!(decision.temporal_class, TemporalClass::Correction);
    assert_eq!(
        decision.justification,
        "temporal_correction_closed_window_past_event"
    );
    assert!((decision.confidence - 0.9).abs() < 1e-9);
    assert!(!decision.windows.record_windows_overlap);
}

#[test]
fn unknown_claim_with_disjoint_event_time_is_reported_as_low_confidence_succession() {
    let earlier = with_event_time(record("a6", "hola mundo", 1_000), Some(1_000), Some(1_000));
    let later = with_event_time(
        with_record_time(record("b6", "buenas tardes", 6_000), 6_000),
        Some(5_000),
        Some(5_000),
    );
    let decision = classify_records(&earlier, &later, ts(9_000)).expect("classifies");
    assert_eq!(decision.verdict, Verdict::Succession);
    assert_eq!(decision.rule_id.as_str(), "C5");
    assert!((decision.confidence - 0.5).abs() < 1e-9);
    assert_eq!(
        decision.justification,
        "temporal_succession_without_lexical_rule"
    );
}

#[test]
fn temporal_classification_mirrors_the_bi_temporal_rules() {
    let earlier = BiTemporal::new(ts(1_000)).with_event_time(
        rhizoma_domain::TimeRange::new(
            Some(ts(1_000)),
            Some(ts(3_000)),
            rhizoma_domain::Granularity::Millisecond,
        )
        .expect("range"),
    );
    let overlapping_later =
        BiTemporal::new(ts(2_000)).with_event_time(rhizoma_domain::TimeRange::point(ts(2_500)));
    assert_eq!(
        classify_temporal_change(&earlier, &overlapping_later, false),
        TemporalClass::Contradiction
    );
    assert_eq!(
        classify_temporal_change(&earlier, &overlapping_later, true),
        TemporalClass::Succession
    );

    let disjoint_later =
        BiTemporal::new(ts(4_000)).with_event_time(rhizoma_domain::TimeRange::point(ts(4_000)));
    assert_eq!(
        classify_temporal_change(&earlier, &disjoint_later, false),
        TemporalClass::Succession
    );

    let closed_earlier = BiTemporal {
        invalidated_at: Some(ts(5_000)),
        ..BiTemporal::new(ts(1_000))
    };
    let past_later =
        BiTemporal::new(ts(6_000)).with_event_time(rhizoma_domain::TimeRange::point(ts(1_500)));
    assert_eq!(
        classify_temporal_change(&closed_earlier, &past_later, false),
        TemporalClass::Correction
    );
    let current_later =
        BiTemporal::new(ts(6_000)).with_event_time(rhizoma_domain::TimeRange::point(ts(9_000)));
    assert_eq!(
        classify_temporal_change(&closed_earlier, &current_later, false),
        TemporalClass::Succession
    );
}

#[test]
fn detection_returns_binding_cases_never_unknown_or_consistent_pairs() {
    let records = vec![
        record("a1", "el servicio usa python", 1_000),
        record("b1", "el servicio solo usa rust", 2_000),
        record("a6", "hola mundo", 3_000),
        record("b6", "buenas tardes", 4_000),
        record("a4", "el cache usa redis", 5_000),
    ];
    let cases = detect_claims(&records, &enabled_policy(), ts(9_000)).expect("cases");
    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].record.verdict, Verdict::Contradiction);
    assert!(cases[0].binding);
    assert_eq!(cases[0].record.earlier.id, id("a1"));
    assert_eq!(cases[0].record.later.id, id("b1"));
}

#[test]
fn the_confidence_floor_gates_binding_without_hiding_the_case() {
    let earlier = with_event_time(record("a6", "hola mundo", 1_000), Some(1_000), Some(1_000));
    let later = with_event_time(
        with_record_time(record("b6", "buenas tardes", 6_000), 6_000),
        Some(5_000),
        Some(5_000),
    );
    let policy = ConsolidationPolicy {
        contradiction: ContradictionPolicy {
            confidence_floor: 0.95,
            ..Default::default()
        },
        ..enabled_policy()
    };
    let cases = detect_claims(&[earlier, later], &policy, ts(9_000)).expect("cases");
    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].record.verdict, Verdict::Succession);
    assert!(!cases[0].binding);
}

#[test]
fn rules_can_be_switched_off_and_pair_evaluation_is_bounded() {
    let records = vec![
        record("a1", "el servicio usa python", 1_000),
        record("b1", "el servicio solo usa rust", 2_000),
        record("c1", "el servicio solo usa go", 3_000),
    ];
    let off = ConsolidationPolicy {
        contradiction: ContradictionPolicy {
            rules_enabled: false,
            ..Default::default()
        },
        ..enabled_policy()
    };
    assert!(
        detect_claims(&records, &off, ts(9_000))
            .expect("cases")
            .is_empty()
    );

    let bounded = ConsolidationPolicy {
        contradiction: ContradictionPolicy {
            max_pairs_per_query: 1,
            ..Default::default()
        },
        ..enabled_policy()
    };
    let cases = detect_claims(&records, &bounded, ts(9_000)).expect("cases");
    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].record.earlier.id, id("a1"));
    assert_eq!(cases[0].record.later.id, id("b1"));
}

#[test]
fn detection_is_deterministic_and_ordered_by_record_time_then_id() {
    let records = vec![
        record("b1", "el servicio solo usa rust", 2_000),
        record("a1", "el servicio usa python", 1_000),
    ];
    let forward = detect_claims(&records, &enabled_policy(), ts(9_000)).expect("cases");
    let mut reversed = records;
    reversed.reverse();
    let backward = detect_claims(&reversed, &enabled_policy(), ts(9_000)).expect("cases");
    assert_eq!(forward, backward);
    assert_eq!(forward.len(), 1);
    assert_eq!(forward[0].record.case_id, "case:a1->b1");
}

#[test]
fn verdict_vocabulary_is_closed_and_serializes_verbatim() {
    let names: Vec<&str> = Verdict::ALL
        .iter()
        .map(|verdict| verdict.as_str())
        .collect();
    assert_eq!(
        names,
        vec!["succession", "contradiction", "consistent", "unknown"]
    );
    for verdict in Verdict::ALL {
        let json = serde_json::to_string(&verdict).expect("serializes");
        assert_eq!(json, format!("\"{}\"", verdict.as_str()));
    }
    assert!(Verdict::Contradiction.is_binding());
    assert!(Verdict::Succession.is_binding());
    assert!(!Verdict::Consistent.is_binding());
    assert!(!Verdict::Unknown.is_binding());
}
