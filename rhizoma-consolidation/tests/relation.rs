//! Related-memory clustering (6.1): lexical, entity and temporal signals.

mod common;

use common::*;
use rhizoma_consolidation::{
    ConsolidationPolicy, RelatedSignalKind, cluster_related, lexical_similarity, temporal_proximity,
};

#[test]
fn lexical_duplicates_cluster_together_and_unrelated_records_stay_apart() {
    let records = vec![
        semantic_record(
            "rec-a",
            "the deploy pipeline uses python",
            "agent:ada",
            1_000,
        ),
        // Far beyond the default record-time proximity window, so only the
        // lexical signal fires for this pair.
        semantic_record(
            "rec-b",
            "the deploy pipeline uses python",
            "agent:ada",
            500_000_000,
        ),
        semantic_record("rec-c", "lunch menu at noon", "agent:ada", 1_000_000_000),
    ];
    let clusters = cluster_related(&records, &enabled_policy()).expect("clusters");
    assert_eq!(clusters.len(), 1);
    let cluster = &clusters[0];
    assert_eq!(cluster.members, vec![id("rec-a"), id("rec-b")]);
    assert_eq!(cluster.signals, vec![RelatedSignalKind::Lexical]);
    assert!((cluster.max_similarity - 1.0).abs() < 1e-9);
    assert_eq!(cluster.pairs.len(), 1);
    assert_eq!(cluster.pairs[0].left, id("rec-a"));
    assert_eq!(cluster.pairs[0].right, id("rec-b"));
    assert!(!cluster.pairs[0].temporal_proximity);
}

#[test]
fn shared_entity_plus_temporal_proximity_clusters_without_lexical_overlap() {
    let first = with_entities(
        with_tags(
            semantic_record("rec-d", "alpha beta gamma", "agent:ada", 10_000),
            &["deploy"],
        ),
        &["person:ada"],
    );
    let second = with_entities(
        semantic_record("rec-e", "omega sigma delta", "agent:ada", 20_000),
        &["person:ada"],
    );
    let clusters = cluster_related(&[first, second], &enabled_policy()).expect("clusters");
    assert_eq!(clusters.len(), 1);
    assert_eq!(clusters[0].members, vec![id("rec-d"), id("rec-e")]);
    assert!(
        clusters[0]
            .signals
            .contains(&RelatedSignalKind::SharedEntity)
    );
    assert!(
        clusters[0]
            .signals
            .contains(&RelatedSignalKind::TemporalProximity)
    );
    assert!(clusters[0].pairs[0].lexical_similarity < 0.8);
    assert_eq!(
        clusters[0].pairs[0].shared_entities,
        vec![entity("person:ada")]
    );
    assert!(clusters[0].pairs[0].temporal_proximity);
}

#[test]
fn a_shared_entity_alone_far_apart_in_time_does_not_cluster() {
    let policy = enabled_policy();
    let first = with_entities(
        semantic_record("rec-f", "alpha beta gamma", "agent:ada", 10_000),
        &["person:ada"],
    );
    let far = 10_000 + policy.temporal_proximity_ms * 3;
    let second = with_entities(
        semantic_record("rec-g", "omega sigma delta", "agent:ada", far),
        &["person:ada"],
    );
    assert!(!temporal_proximity(
        &first,
        &second,
        policy.temporal_proximity_ms
    ));
    let clusters = cluster_related(&[first, second], &policy).expect("clusters");
    assert!(clusters.is_empty());
}

#[test]
fn overlapping_event_time_windows_count_as_temporal_proximity() {
    let first = with_event_time(
        semantic_record("rec-h", "alpha beta", "agent:ada", 10_000),
        Some(1_000),
        Some(10_000),
    );
    let second = with_event_time(
        semantic_record("rec-i", "gamma delta", "agent:ada", 500_000_000),
        Some(5_000),
        Some(20_000),
    );
    // Record times are far apart; event times overlap.
    assert!(temporal_proximity(&first, &second, 86_400_000));
}

#[test]
fn min_cluster_filters_clusters_below_the_threshold() {
    let records = vec![
        semantic_record(
            "rec-a",
            "the deploy pipeline uses python",
            "agent:ada",
            1_000,
        ),
        semantic_record(
            "rec-b",
            "the deploy pipeline uses python",
            "agent:ada",
            2_000,
        ),
    ];
    let policy = ConsolidationPolicy {
        min_cluster: 3,
        ..enabled_policy()
    };
    let clusters = cluster_related(&records, &policy).expect("clusters");
    assert!(clusters.is_empty());
}

#[test]
fn clustering_is_deterministic_under_input_permutation() {
    let records = vec![
        semantic_record(
            "rec-z",
            "the deploy pipeline uses python",
            "agent:ada",
            4_000,
        ),
        with_entities(
            semantic_record(
                "rec-a",
                "the deploy pipeline uses python",
                "agent:ada",
                1_000,
            ),
            &["person:ada"],
        ),
        with_entities(
            semantic_record("rec-b", "alpha beta gamma", "agent:ada", 2_000),
            &["person:ada"],
        ),
    ];
    let forward = cluster_related(&records, &enabled_policy()).expect("clusters");
    let mut reversed = records;
    reversed.reverse();
    let backward = cluster_related(&reversed, &enabled_policy()).expect("clusters");
    assert_eq!(forward, backward);
    assert_eq!(
        forward[0].members,
        vec![id("rec-a"), id("rec-b"), id("rec-z")]
    );
}

#[test]
fn lexical_similarity_folds_case_and_accents() {
    let similarity = lexical_similarity(
        "Configuración del servidor",
        "configuracion del servidor",
        3,
    )
    .expect("similarity");
    assert!((similarity - 1.0).abs() < 1e-9);
}

#[test]
fn lexical_similarity_rejects_a_zero_shingle_window() {
    let error = lexical_similarity("a b", "a b", 0).expect_err("refuses");
    assert!(error.to_string().contains("shingle"));
}

#[test]
fn inactive_records_never_join_a_cluster() {
    let closed = closed_at(
        semantic_record(
            "rec-a",
            "the deploy pipeline uses python",
            "agent:ada",
            1_000,
        ),
        2_000,
    );
    let active = semantic_record(
        "rec-b",
        "the deploy pipeline uses python",
        "agent:ada",
        3_000,
    );
    let clusters = cluster_related(&[closed, active], &enabled_policy()).expect("clusters");
    assert!(clusters.is_empty());
}

#[test]
fn invalid_thresholds_are_refused() {
    for policy in [
        ConsolidationPolicy {
            similarity_threshold: 0.0,
            ..enabled_policy()
        },
        ConsolidationPolicy {
            similarity_threshold: 1.5,
            ..enabled_policy()
        },
        ConsolidationPolicy {
            shingle_size: 0,
            ..enabled_policy()
        },
        ConsolidationPolicy {
            min_cluster: 0,
            ..enabled_policy()
        },
        ConsolidationPolicy {
            max_writes_per_run: 0,
            ..enabled_policy()
        },
        ConsolidationPolicy {
            min_pattern_support: 0,
            ..enabled_policy()
        },
        ConsolidationPolicy {
            max_gist_tokens: 0,
            ..enabled_policy()
        },
        ConsolidationPolicy {
            temporal_proximity_ms: -1,
            ..enabled_policy()
        },
    ] {
        assert!(policy.validate().is_err());
    }
}
