//! Spreading activation / priming contract (T36, S9), migrated from
//! `memory_activation.py`: opt-in, deterministic, bounded, no hidden state.

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::{MemoryId, Relation, RelationKind, SourceRef, Timestamp};
use rhizoma_memory::{
    ActivationConfig, ActivationEdge, ActivationParams, DEFAULT_DECAY_PER_HOP,
    DEFAULT_HALF_LIFE_DAYS, DEFAULT_HOPS, DEFAULT_MIN_WEIGHT, DEFAULT_PER_FACT,
    DEFAULT_TOTAL_FACTOR, MemoryError, MemoryResult, NodeId, parse_aware_instant,
    prime_working_context, spread_activation, top_activated,
};

const NOW: &str = "2026-07-15T00:00:00+00:00";
const HALF_LIFE_BEFORE: &str = "2026-06-15T00:00:00+00:00"; // exactly 30 days before NOW
const OLDER: &str = "2026-06-14T00:00:00+00:00"; // 31 days before NOW
const YOUNGER: &str = "2026-06-16T00:00:00+00:00"; // 29 days before NOW
const BEFORE_NOW: &str = "2026-07-14T23:59:59+00:00";
const AFTER_NOW: &str = "2026-07-15T00:00:01+00:00";

fn nid(raw: &str) -> NodeId {
    NodeId::Text(raw.to_string())
}

fn now() -> Timestamp {
    parse_aware_instant(NOW).expect("pinned now instant")
}

fn seed_ids(seeds: &[&str]) -> Vec<NodeId> {
    seeds.iter().map(|seed| nid(seed)).collect()
}

fn rel(from: &str, to: &str) -> ActivationEdge {
    ActivationEdge::new(nid(from), nid(to), "mentions", 0.5)
}

fn rel_at(from: &str, to: &str, weight: f64, valid_from: &str) -> ActivationEdge {
    ActivationEdge::new(nid(from), nid(to), "mentions", weight).with_valid_from(valid_from)
}

fn spread_with(
    edges: &[ActivationEdge],
    seeds: &[&str],
    params: ActivationParams,
    instant: Timestamp,
) -> BTreeMap<NodeId, f64> {
    spread_activation(edges, &seed_ids(seeds), &params, instant).expect("spread succeeds")
}

fn spread(edges: &[ActivationEdge], seeds: &[&str]) -> BTreeMap<NodeId, f64> {
    spread_with(edges, seeds, ActivationParams::default(), now())
}

fn configuration_error<T>(result: MemoryResult<T>) -> String {
    match result {
        Err(MemoryError::Configuration(message)) => message,
        Err(other) => panic!("expected configuration error, got {other}"),
        Ok(_) => panic!("expected configuration error, got success"),
    }
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "expected {expected}, got {actual}"
    );
}

fn key_set(scores: &BTreeMap<NodeId, f64>) -> BTreeSet<String> {
    scores.keys().map(ToString::to_string).collect()
}

fn text_set(values: &[&str]) -> BTreeSet<String> {
    values.iter().map(|value| (*value).to_string()).collect()
}

// --- the stated priors ----------------------------------------------------------------

#[test]
fn signature_defaults_match_the_shipped_budget_constants() {
    assert_eq!(DEFAULT_HOPS, 2);
    assert_eq!(DEFAULT_DECAY_PER_HOP, 0.5);
    assert_eq!(DEFAULT_HALF_LIFE_DAYS, 30.0);
    assert_eq!(DEFAULT_MIN_WEIGHT, 0.5);
    assert_eq!(DEFAULT_PER_FACT, 3);
    assert_eq!(DEFAULT_TOTAL_FACTOR, 2);
    let params = ActivationParams::default();
    assert_eq!(params.hops, DEFAULT_HOPS);
    assert_eq!(params.decay_per_hop, DEFAULT_DECAY_PER_HOP);
    assert_eq!(params.half_life_days, DEFAULT_HALF_LIFE_DAYS);
    assert_eq!(params.min_weight, DEFAULT_MIN_WEIGHT);
    assert_eq!(params.per_fact, DEFAULT_PER_FACT);
    assert_eq!(params.total_factor, DEFAULT_TOTAL_FACTOR);
}

// --- the activation curve -------------------------------------------------------------

#[test]
fn seeds_start_at_exactly_one() {
    let alone = spread(&[], &["a"]);
    assert_eq!(key_set(&alone), text_set(&["a"]));
    assert_eq!(alone[&nid("a")], 1.0);

    let cycle = vec![
        rel("a", "b"),
        ActivationEdge::new(nid("b"), nid("a"), "mentions", 0.5).with_valid_from(NOW),
    ];
    let scores = spread(&cycle, &["a"]);
    assert_eq!(scores[&nid("a")], 1.0, "a seed reachable from itself stays 1.0");
    assert_close(scores[&nid("b")], 0.25);
}

#[test]
fn one_hop_neighbour_gets_decay_times_weight_times_time_factor() {
    let half_life = vec![rel_at("a", "b", 1.0, HALF_LIFE_BEFORE)];
    let scores = spread(&half_life, &["a"]);
    assert_close(scores[&nid("b")], 0.5 * 1.0 * 0.5);

    // No valid_from at all -> no time decay, never raises.
    let plain = spread(&[rel("a", "b")], &["a"]);
    assert_close(plain[&nid("b")], 0.25);
}

#[test]
fn two_hop_is_smaller_than_one_hop() {
    let edges = vec![
        rel_at("a", "b", 1.0, NOW),
        rel_at("b", "c", 1.0, NOW),
    ];
    let params = ActivationParams {
        hops: 2,
        ..Default::default()
    };
    let scores = spread_with(&edges, &["a"], params, now());
    assert_close(scores[&nid("b")], 0.5);
    assert_close(scores[&nid("c")], 0.25);
    assert!(scores[&nid("c")] < scores[&nid("b")] && scores[&nid("b")] < scores[&nid("a")]);
}

#[test]
fn decay_per_hop_is_monotonic() {
    let edges = vec![rel_at("a", "b", 1.0, NOW)];
    let value = |decay: f64| {
        let params = ActivationParams {
            decay_per_hop: decay,
            ..Default::default()
        };
        spread_with(&edges, &["a"], params, now())[&nid("b")]
    };
    let low = value(0.25);
    let mid = value(0.5);
    let high = value(0.9);
    assert!(low < mid && mid < high);
    assert_close(low, 0.25);
    assert_close(high, 0.9);
}

#[test]
fn time_decay_halves_at_half_life_days() {
    let params = ActivationParams {
        decay_per_hop: 1.0,
        ..Default::default()
    };
    let at_half_life =
        spread_with(&[rel_at("a", "b", 1.0, HALF_LIFE_BEFORE)], &["a"], params, now());
    assert_close(at_half_life[&nid("b")], 0.5);
    let older = spread_with(&[rel_at("a", "b", 1.0, OLDER)], &["a"], params, now());
    let younger = spread_with(&[rel_at("a", "b", 1.0, YOUNGER)], &["a"], params, now());
    assert!(older[&nid("b")] < at_half_life[&nid("b")]);
    assert!(at_half_life[&nid("b")] < younger[&nid("b")]);
    assert_close(older[&nid("b")], 0.5_f64.powf(31.0 / 30.0));
    assert_close(younger[&nid("b")], 0.5_f64.powf(29.0 / 30.0));
}

#[test]
fn future_valid_from_clamps_age_to_zero_days() {
    let edges = vec![rel_at("a", "b", 1.0, "2026-07-16T00:00:00+00:00")];
    let scores = spread(&edges, &["a"]);
    assert_close(scores[&nid("b")], 0.5);
}

#[test]
fn edge_invalidated_at_or_before_now_is_excluded_and_future_is_included() {
    let before = vec![rel_at("a", "b", 1.0, NOW).with_invalid_at(BEFORE_NOW)];
    assert!(
        !spread(&before, &["a"]).contains_key(&nid("b")),
        "an edge invalidated before now is never traversed"
    );
    let at_now = vec![rel_at("a", "b", 1.0, NOW).with_invalid_at(NOW)];
    assert!(
        !spread(&at_now, &["a"]).contains_key(&nid("b")),
        "invalid_at == now is inside the closed window"
    );
    let future = vec![rel_at("a", "b", 1.0, NOW).with_invalid_at(AFTER_NOW)];
    assert!(
        spread(&future, &["a"]).contains_key(&nid("b")),
        "a future invalidation leaves the edge traversable"
    );
    let unbounded = vec![rel_at("a", "b", 1.0, NOW)];
    assert!(
        spread(&unbounded, &["a"]).contains_key(&nid("b")),
        "no invalid_at is an unbounded validity window"
    );
}

#[test]
fn min_weight_filters_edges_exactly_at_the_boundary() {
    let edges = vec![
        rel_at("a", "weak", 0.4, NOW),
        rel_at("a", "edge", 0.5, NOW),
    ];
    let scores = spread(&edges, &["a"]);
    assert!(!scores.contains_key(&nid("weak")));
    assert!(scores.contains_key(&nid("edge")));
    assert_close(scores[&nid("edge")], 0.25);
}

// --- the budget, as data --------------------------------------------------------------

#[test]
fn per_fact_budget_is_respected_exactly() {
    let edges = vec![
        rel_at("s", "n1", 1.0, NOW),
        rel_at("s", "n2", 0.75, NOW),
        rel_at("s", "n3", 0.5, NOW),
        rel_at("s", "n4", 0.5, NOW),
        rel_at("s", "n5", 0.5, NOW),
    ];
    let params = ActivationParams {
        hops: 1,
        per_fact: 2,
        ..Default::default()
    };
    let scores = spread_with(&edges, &["s"], params, now());
    assert_eq!(key_set(&scores), text_set(&["s", "n1", "n2"]));
    assert_close(scores[&nid("n1")], 0.5);
    assert_close(scores[&nid("n2")], 0.375);
}

#[test]
fn total_factor_budget_caps_additions_per_hop_exactly() {
    let edges = vec![
        rel_at("a", "a1", 1.0, NOW),
        rel_at("a", "a2", 1.0, NOW),
        rel_at("a", "a3", 1.0, NOW),
        rel_at("b", "b1", 1.0, NOW),
        rel_at("b", "b2", 1.0, NOW),
        rel_at("b", "b3", 1.0, NOW),
    ];
    let params = ActivationParams {
        hops: 1,
        total_factor: 1,
        ..Default::default()
    };
    let scores = spread_with(&edges, &["a", "b"], params, now());
    assert_eq!(key_set(&scores), text_set(&["a", "b", "a1", "a2"]));
    assert_eq!(scores.len() - 2, 2, "total_factor * len(seeds) = 2 additions per hop");
}

// --- termination, aggregation and determinism -----------------------------------------

#[test]
fn cycles_terminate() {
    let edges = vec![
        rel_at("a", "b", 1.0, NOW),
        rel_at("b", "c", 1.0, NOW),
        rel_at("c", "d", 1.0, NOW),
        rel_at("d", "a", 1.0, NOW),
    ];
    let params = ActivationParams {
        hops: 10,
        ..Default::default()
    };
    let scores = spread_with(&edges, &["a"], params, now());
    assert_eq!(key_set(&scores), text_set(&["a", "b", "c", "d"]));
    assert_close(scores[&nid("a")], 1.0);
    assert_close(scores[&nid("b")], 0.5);
    assert_close(scores[&nid("c")], 0.25);
    assert_close(scores[&nid("d")], 0.5);
}

#[test]
fn self_loop_reaches_nothing() {
    let scores = spread(&[rel("a", "a")], &["a"]);
    assert_eq!(key_set(&scores), text_set(&["a"]));
    assert_close(scores[&nid("a")], 1.0);
}

#[test]
fn multiple_seeds_combine_by_max_aggregation() {
    let edges = vec![
        rel_at("a", "x", 1.0, NOW),
        rel_at("b", "x", 0.5, NOW),
    ];
    let params = ActivationParams {
        hops: 1,
        ..Default::default()
    };
    let scores = spread_with(&edges, &["a", "b"], params, now());
    assert_close(scores[&nid("x")], 0.5);
    assert_eq!(scores[&nid("a")], 1.0);
    assert_eq!(scores[&nid("b")], 1.0);
    let reversed = spread_with(&edges, &["b", "a"], params, now());
    assert_eq!(reversed, scores);
}

#[test]
fn results_are_deterministic_across_relation_insertion_orders() {
    let forward_edges = vec![
        rel_at("a", "b", 0.9, NOW),
        rel_at("b", "c", 0.8, NOW),
        rel_at("a", "c", 0.6, NOW),
        rel_at("c", "d", 0.7, NOW),
        rel_at("d", "b", 1.0, NOW),
    ];
    let backward_edges: Vec<ActivationEdge> = forward_edges.iter().rev().cloned().collect();
    let params = ActivationParams {
        hops: 3,
        ..Default::default()
    };
    let forward = spread_with(&forward_edges, &["a"], params, now());
    let backward = spread_with(&backward_edges, &["a"], params, now());
    assert_eq!(forward, backward);
    assert_eq!(key_set(&forward), text_set(&["a", "b", "c", "d"]));
}

#[test]
fn duplicate_seeds_are_collapsed() {
    let scores = spread(&[], &["b", "a", "b"]);
    assert_eq!(key_set(&scores), text_set(&["a", "b"]));
    assert_eq!(scores[&nid("a")], 1.0);
    assert_eq!(scores[&nid("b")], 1.0);
}

#[test]
fn empty_inputs_are_documented_no_ops() {
    assert!(spread(&[], &[]).is_empty());
    let seeds = spread(&[], &["a", "b"]);
    assert_eq!(key_set(&seeds), text_set(&["a", "b"]));
    assert_eq!(seeds[&nid("a")], 1.0);
    assert_eq!(seeds[&nid("b")], 1.0);
}

// --- loud validation ------------------------------------------------------------------

#[test]
fn invalid_scalars_raise_with_the_exact_message() {
    let cases: Vec<(ActivationParams, String)> = vec![
        (
            ActivationParams {
                hops: 0,
                ..Default::default()
            },
            "spread_activation hops must be a positive integer, got 0".to_string(),
        ),
        (
            ActivationParams {
                decay_per_hop: 1.5,
                ..Default::default()
            },
            "spread_activation decay_per_hop must be a finite number within [0.0, 1.0], got 1.5"
                .to_string(),
        ),
        (
            ActivationParams {
                decay_per_hop: f64::NAN,
                ..Default::default()
            },
            "spread_activation decay_per_hop must be a finite number within [0.0, 1.0], got NaN"
                .to_string(),
        ),
        (
            ActivationParams {
                half_life_days: 0.0,
                ..Default::default()
            },
            "spread_activation half_life_days must be a positive finite number, got 0.0"
                .to_string(),
        ),
        (
            ActivationParams {
                half_life_days: -1.0,
                ..Default::default()
            },
            "spread_activation half_life_days must be a positive finite number, got -1.0"
                .to_string(),
        ),
        (
            ActivationParams {
                min_weight: 2.0,
                ..Default::default()
            },
            "spread_activation min_weight must be a finite number within [0.0, 1.0], got 2.0"
                .to_string(),
        ),
        (
            ActivationParams {
                per_fact: 0,
                ..Default::default()
            },
            "spread_activation per_fact must be a positive integer, got 0".to_string(),
        ),
        (
            ActivationParams {
                total_factor: 0,
                ..Default::default()
            },
            "spread_activation total_factor must be a positive integer, got 0".to_string(),
        ),
    ];
    for (params, expected) in cases {
        let error = configuration_error(spread_activation(&[], &seed_ids(&["a"]), &params, now()));
        assert_eq!(error, expected);
    }
}

#[test]
fn parse_aware_instant_pins_the_timezone_requirement() {
    let base = parse_aware_instant(NOW).expect("pinned instant parses");
    assert_eq!(
        parse_aware_instant("2026-07-15T00:00:00Z").expect("Z parses"),
        base
    );
    assert_eq!(
        parse_aware_instant("2026-07-15T02:00:00+02:00").expect("offset parses"),
        base
    );
    assert_eq!(
        parse_aware_instant("2026-07-15T00:00:00.250Z")
            .expect("fraction parses")
            .millis(),
        base.millis() + 250
    );

    for bad in [
        "not-a-time",
        "2026-07-15T00:00:00",
        "2026-07-15T00:00:00.123",
        "2026-07-15",
        "",
        "2026-13-15T00:00:00+00:00",
        "2026-02-30T00:00:00+00:00",
        "2026-07-15T00:00:00+00:00extra",
    ] {
        let error = configuration_error(parse_aware_instant(bad));
        assert_eq!(
            error,
            format!("now must be a timezone-aware ISO-8601 instant, got {bad:?}")
        );
    }
}

// --- robustness: damaged optional fields never raise ----------------------------------

#[test]
fn damaged_optional_fields_never_raise() {
    let edges = vec![
        ActivationEdge::new(nid("a"), nid("b"), "mentions", 0.8).with_valid_from("garbage"),
        ActivationEdge::new(nid("a"), nid("c"), "mentions", 0.8).with_invalid_at("also garbage"),
        ActivationEdge::new(nid("a"), nid("d"), "mentions", 0.8)
            .with_valid_from("2026-06-15T00:00:00")
            .with_invalid_at("2026-07-16T00:00:00"),
    ];
    let params = ActivationParams {
        total_factor: 5,
        ..Default::default()
    };
    let scores = spread_with(&edges, &["a"], params, now());
    assert_eq!(key_set(&scores), text_set(&["a", "b", "c", "d"]));
    assert_eq!(scores[&nid("a")], 1.0);
    assert_close(scores[&nid("b")], 0.4);
    assert_close(scores[&nid("c")], 0.4);
    assert_close(scores[&nid("d")], 0.4);
}

#[test]
fn damaged_core_fields_cost_the_edge_not_the_call() {
    let edges = vec![
        rel_at("a", "nan", f64::NAN, NOW),
        rel_at("a", "inf", f64::INFINITY, NOW),
        rel_at("a", "ok", 0.8, NOW),
    ];
    let scores = spread(&edges, &["a"]);
    assert_eq!(key_set(&scores), text_set(&["a", "ok"]));
    assert_close(scores[&nid("ok")], 0.4);
}

// --- purity and inertness -------------------------------------------------------------

#[test]
fn the_input_relations_are_never_mutated() {
    let edges = vec![
        rel_at("a", "b", 0.9, NOW),
        rel_at("b", "c", 0.8, NOW).with_invalid_at(AFTER_NOW),
    ];
    let before = edges.clone();
    let params = ActivationParams {
        hops: 2,
        ..Default::default()
    };
    spread_with(&edges, &["a"], params, now());
    assert_eq!(edges, before);
}

#[test]
fn activation_edges_project_domain_relations() {
    let source = SourceRef::new("rhizoma", None, None).expect("valid source");
    let relation = Relation::new(
        MemoryId::new("a").expect("valid id"),
        MemoryId::new("b").expect("valid id"),
        RelationKind::Mentions,
        0.8,
        source,
    )
    .expect("valid relation");
    let edge = ActivationEdge::from_relation(&relation);
    assert_eq!(edge.from, nid("a"));
    assert_eq!(edge.to, nid("b"));
    assert_eq!(edge.kind, "mentions");
    assert_eq!(edge.weight, 0.8);
    let scores = spread(&[edge], &["a"]);
    assert_close(scores[&nid("b")], 0.4);
}

#[test]
fn opt_in_gate_is_inert_by_default() {
    let config = ActivationConfig::default();
    assert!(!config.enabled, "activation/priming is off by default");
    assert!(!config.is_enabled());
    let edges = vec![rel_at("a", "b", 1.0, NOW)];
    let primed =
        prime_working_context(&edges, &seed_ids(&["a"]), &config, now()).expect("inert call");
    assert!(primed.is_empty(), "a disabled gate primes nothing");

    // A disabled gate reads nothing: even a malformed config is inert.
    let malformed = ActivationConfig {
        enabled: false,
        min_activation: 2.0,
        ..Default::default()
    };
    let primed =
        prime_working_context(&edges, &seed_ids(&["a"]), &malformed, now()).expect("inert call");
    assert!(primed.is_empty());

    let enabled = ActivationConfig::enabled();
    assert!(enabled.is_enabled());
}

#[test]
fn prime_working_context_primes_by_threshold_and_budget() {
    let edges = vec![
        rel_at("a", "b", 1.0, NOW),
        rel_at("a", "c", 0.5, NOW),
    ];
    let config = ActivationConfig {
        enabled: true,
        min_activation: 0.3,
        ..Default::default()
    };
    let primed =
        prime_working_context(&edges, &seed_ids(&["a"]), &config, now()).expect("prime succeeds");
    let ids: Vec<NodeId> = primed.iter().map(|(id, _)| id.clone()).collect();
    assert_eq!(ids, vec![nid("a"), nid("b")]);
    assert_close(primed[0].1, 1.0);
    assert_close(primed[1].1, 0.5);

    let bounded = ActivationConfig {
        enabled: true,
        min_activation: 0.0,
        limit: Some(1),
        ..Default::default()
    };
    let top =
        prime_working_context(&edges, &seed_ids(&["a"]), &bounded, now()).expect("prime succeeds");
    assert_eq!(top.len(), 1);
    assert_eq!(top[0].0, nid("a"));

    // The threshold boundary is inclusive.
    let boundary = ActivationConfig {
        enabled: true,
        min_activation: 0.5,
        ..Default::default()
    };
    let primed =
        prime_working_context(&edges, &seed_ids(&["a"]), &boundary, now()).expect("prime succeeds");
    assert_eq!(primed.len(), 2);
}

#[test]
fn activation_config_validation_is_loud() {
    let edges = vec![rel_at("a", "b", 1.0, NOW)];
    let bad_threshold = ActivationConfig {
        enabled: true,
        min_activation: 1.5,
        ..Default::default()
    };
    assert_eq!(
        configuration_error(prime_working_context(
            &edges,
            &seed_ids(&["a"]),
            &bad_threshold,
            now()
        )),
        "prime_working_context min_activation must be a finite number within [0.0, 1.0], got 1.5"
    );
    let bad_limit = ActivationConfig {
        enabled: true,
        limit: Some(0),
        ..Default::default()
    };
    assert_eq!(
        configuration_error(prime_working_context(
            &edges,
            &seed_ids(&["a"]),
            &bad_limit,
            now()
        )),
        "prime_working_context limit must be a positive integer or None, got 0"
    );
    let bad_params = ActivationConfig {
        enabled: true,
        params: ActivationParams {
            hops: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(
        configuration_error(prime_working_context(
            &edges,
            &seed_ids(&["a"]),
            &bad_params,
            now()
        )),
        "spread_activation hops must be a positive integer, got 0"
    );
}

// --- top_activated: one documented total order -----------------------------------------

#[test]
fn top_activated_gives_one_documented_total_order() {
    let mut scores: BTreeMap<NodeId, f64> = BTreeMap::new();
    scores.insert(nid("b"), 0.9);
    scores.insert(nid("a"), 1.0);
    scores.insert(NodeId::Int(2), 1.0);
    scores.insert(NodeId::Int(1), 0.5);

    let ordered = top_activated(&scores, 10).expect("valid scores");
    assert_eq!(
        ordered,
        vec![
            (NodeId::Int(2), 1.0),
            (nid("a"), 1.0),
            (nid("b"), 0.9),
            (NodeId::Int(1), 0.5),
        ]
    );
    assert_eq!(
        top_activated(&scores, 2).expect("valid limit"),
        vec![(NodeId::Int(2), 1.0), (nid("a"), 1.0)]
    );
    assert_eq!(
        top_activated(&BTreeMap::new(), 3).expect("empty map"),
        Vec::new()
    );
    assert_eq!(
        configuration_error(top_activated(&scores, 0)),
        "top_activated limit must be a positive integer, got 0"
    );
    let mut invalid = BTreeMap::new();
    invalid.insert(nid("a"), f64::NAN);
    assert_eq!(
        configuration_error(top_activated(&invalid, 1)),
        "top_activated needs finite numeric activations, got NaN for id a"
    );
}
