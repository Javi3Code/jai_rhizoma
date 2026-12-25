//! Predictive warm-up (6.6): disabled by default, deterministic scoring policy,
//! bounded work, measurable metrics and working-memory writes under a TTL.

mod common;

use common::*;
use proptest::prelude::*;
use rhizoma_context::warmup::{
    DEFAULT_CONTEXT_WINDOW, DEFAULT_DECAY, DEFAULT_MIN_SCORE, DEFAULT_TOP_K, WARM_DECAY_UNIT_MS,
    WarmupConfig, WarmupMetrics, predictive_score, predictive_warmup,
};
use rhizoma_context::*;
use rhizoma_domain::{EntityKey, MemoryKind, Scope};
use rhizoma_intelligence::FeedbackParams;

fn entity(raw: &str) -> EntityKey {
    EntityKey::new(raw).expect("valid entity key")
}

fn task(ada: &rhizoma_domain::AgentId) -> TaskContext {
    TaskContext {
        agent: ada.clone(),
        session_id: "session-warm".to_string(),
        task: "deploy the service".to_string(),
        recent: vec![id("r-recent")],
        entities: vec![entity("project:deploy")],
    }
}

fn enabled_budget() -> WarmBudget {
    WarmBudget {
        enabled: true,
        ..WarmBudget::default()
    }
}

fn record_with(
    id_raw: &str,
    content: &str,
    importance: f64,
    entities: &[&str],
) -> rhizoma_domain::MemoryRecord {
    let mut record = episodic_record(id_raw, content, Scope::Global, "agent:ada", 1_000);
    record.importance = importance;
    for raw in entities {
        record.entities.insert(entity(raw));
    }
    record
}

#[test]
fn predictive_warmup_is_disabled_by_default() {
    let budget = WarmBudget::default();
    assert!(!budget.enabled);
    assert!(!budget.write_working_memory);
    assert_eq!(budget.max_records, DEFAULT_MAX_RECORDS);
    assert_eq!(budget.max_tokens, DEFAULT_MAX_TOKENS);
    assert_eq!(budget.ttl_ms, DEFAULT_TTL_MS);
    assert_eq!(budget.max_candidates, DEFAULT_MAX_CANDIDATES);

    let ada = agent("agent:ada");
    let records = vec![record_with("r-recent", "content", 0.9, &[])];
    let report = ContextPredictor::new()
        .predict(&task(&ada), &budget, &records, ts(5_000))
        .expect("predicts");
    assert!(!report.enabled);
    assert!(report.items.is_empty());
    assert_eq!(report.text, "");
    assert_eq!(report.tokens_used, 0);
    assert_eq!(report.considered, 0);
    assert_eq!(report.warmed, 0);
    assert_eq!(report.skipped, 0);
    assert!(report.working.is_empty());
    assert!(!report.truncated);
}

#[test]
fn a_disabled_run_leaves_the_metrics_untouched() {
    let ada = agent("agent:ada");
    let budget = WarmBudget::default();
    let records = vec![record_with("r-recent", "content", 0.9, &[])];
    let report = ContextPredictor::new()
        .predict(&task(&ada), &budget, &records, ts(5_000))
        .expect("predicts");
    let mut metrics = PredictionMetrics::new();
    metrics.record_run(&report);
    let snapshot = metrics.snapshot();
    assert_eq!(snapshot.runs, 0);
    assert_eq!(snapshot.warmed, 0);
    assert_eq!(snapshot.tokens_warmed, 0);
    assert_eq!(metrics.hit_rate(), 0.0);
    assert_eq!(metrics.wasted_ratio(), 0.0);
}

#[test]
fn recent_and_task_adjacent_records_score_highest() {
    let ada = agent("agent:ada");
    let records = vec![
        record_with("r-plain", "unrelated notes", 0.1, &[]),
        record_with("r-adjacent", "deploy runbook", 0.5, &["project:deploy"]),
        record_with("r-recent", "last turn content", 0.9, &[]),
    ];
    let budget = WarmBudget {
        enabled: true,
        max_records: 2,
        ..WarmBudget::default()
    };
    let report = ContextPredictor::new()
        .predict(&task(&ada), &budget, &records, ts(5_000))
        .expect("predicts");
    assert!(report.enabled);
    assert_eq!(report.considered, 3);
    assert_eq!(report.warmed, 2);
    assert_eq!(report.skipped, 1);
    let ids: Vec<String> = report
        .items
        .iter()
        .map(|item| item.id.as_ref().expect("id").to_string())
        .collect();
    assert_eq!(ids, vec!["r-recent", "r-adjacent"]);
    assert!(report.tokens_used <= budget.max_tokens);
}

#[test]
fn the_prediction_is_deterministic() {
    let ada = agent("agent:ada");
    let records = vec![
        record_with("r-plain", "unrelated notes", 0.1, &[]),
        record_with("r-adjacent", "deploy runbook", 0.5, &["project:deploy"]),
        record_with("r-recent", "last turn content", 0.9, &[]),
    ];
    let budget = enabled_budget();
    let predictor = ContextPredictor::new();
    let first = predictor
        .predict(&task(&ada), &budget, &records, ts(5_000))
        .expect("predicts");
    let second = predictor
        .predict(&task(&ada), &budget, &records, ts(5_000))
        .expect("predicts");
    assert_eq!(first, second);
    assert_eq!(
        serde_json::to_string(&first).expect("serializes"),
        serde_json::to_string(&second).expect("serializes")
    );
}

#[test]
fn the_candidate_window_bounds_the_hot_path() {
    let ada = agent("agent:ada");
    let records: Vec<rhizoma_domain::MemoryRecord> = (0..6)
        .map(|index| record_with(&format!("r-{index}"), "content", 0.5, &[]))
        .collect();
    let budget = WarmBudget {
        enabled: true,
        max_candidates: 2,
        ..WarmBudget::default()
    };
    let report = ContextPredictor::new()
        .predict(&task(&ada), &budget, &records, ts(5_000))
        .expect("predicts");
    assert_eq!(report.considered, 2);
    assert!(report.warmed <= 2);
}

#[test]
fn records_the_agent_may_not_read_are_never_warmed() {
    let ada = agent("agent:ada");
    let secret = episodic_record(
        "r-secret",
        "bob's private notes",
        Scope::Private(agent("agent:bob")),
        "agent:bob",
        1_000,
    );
    let report = ContextPredictor::new()
        .predict(&task(&ada), &enabled_budget(), &[secret], ts(5_000))
        .expect("predicts");
    assert!(report.items.is_empty());
    assert_eq!(report.warmed, 0);
}

#[test]
fn the_warm_budget_is_a_hard_token_ceiling() {
    let ada = agent("agent:ada");
    let records = vec![
        record_with("r-recent", &"r".repeat(200), 0.9, &[]),
        record_with("r-adjacent", &"a".repeat(200), 0.5, &["project:deploy"]),
    ];
    let budget = WarmBudget {
        enabled: true,
        max_tokens: 10,
        ..WarmBudget::default()
    };
    let report = ContextPredictor::new()
        .predict(&task(&ada), &budget, &records, ts(5_000))
        .expect("predicts");
    assert!(report.tokens_used <= 10);
    assert!(report.warmed <= 1);
    assert!(report.truncated);
}

#[test]
fn warming_writes_only_working_records_under_the_budget_ttl() {
    let ada = agent("agent:ada");
    let records = vec![record_with("r-recent", "last turn content", 0.9, &[])];
    let budget = WarmBudget {
        enabled: true,
        write_working_memory: true,
        ttl_ms: 30_000,
        max_tokens: 128,
        ..WarmBudget::default()
    };
    let report = ContextPredictor::new()
        .predict(&task(&ada), &budget, &records, ts(5_000))
        .expect("predicts");
    assert_eq!(report.working.len(), 1);
    let working = &report.working[0];
    assert_eq!(working.kind, MemoryKind::Working);
    assert_eq!(working.created_at, ts(5_000));
    match &working.body {
        rhizoma_domain::KindBody::Working(body) => {
            assert_eq!(body.owner_session, "session-warm");
            assert_eq!(body.ttl_ms, 30_000);
            assert_eq!(body.token_budget, 128);
        }
        other => panic!("unexpected body: {other:?}"),
    }
    assert!(working.id.as_str().starts_with("warm:session-warm:"));
}

#[test]
fn without_the_write_knob_no_working_record_is_created() {
    let ada = agent("agent:ada");
    let records = vec![record_with("r-recent", "last turn content", 0.9, &[])];
    let report = ContextPredictor::new()
        .predict(&task(&ada), &enabled_budget(), &records, ts(5_000))
        .expect("predicts");
    assert_eq!(report.warmed, 1);
    assert!(report.working.is_empty());
}

#[test]
fn metrics_report_the_hit_rate_and_the_wasted_ratio() {
    let ada = agent("agent:ada");
    let records = vec![
        record_with("r-recent", "last turn content", 0.9, &[]),
        record_with("r-adjacent", "deploy runbook", 0.5, &["project:deploy"]),
    ];
    let report = ContextPredictor::new()
        .predict(&task(&ada), &enabled_budget(), &records, ts(5_000))
        .expect("predicts");
    assert_eq!(report.warmed, 2);

    let mut metrics = PredictionMetrics::new();
    metrics.record_run(&report);
    assert_eq!(metrics.snapshot().runs, 1);
    assert_eq!(metrics.snapshot().warmed, 2);
    assert_eq!(metrics.snapshot().tokens_warmed, report.tokens_used);
    assert!(metrics.record_use(&id("r-recent")));
    assert!(!metrics.record_use(&id("r-recent")));
    assert!(!metrics.record_use(&id("never-warmed")));

    let snapshot = metrics.snapshot();
    assert_eq!(snapshot.hits, 1);
    assert_eq!(snapshot.misses, 1);
    assert_eq!(snapshot.hit_rate, 0.5);
    assert_eq!(snapshot.wasted_ratio, 0.5);
    assert_eq!(metrics.hit_rate(), 0.5);
    assert_eq!(metrics.wasted_ratio(), 0.5);
}

#[test]
fn a_record_without_a_readable_predicate_is_never_retracted_via_warmup() {
    // Guards the warm-up path against inventing state: a run only produces
    // working records, never retraction or invalidation data.
    let ada = agent("agent:ada");
    let records = vec![record_with("r-recent", "last turn content", 0.9, &[])];
    let budget = WarmBudget {
        enabled: true,
        write_working_memory: true,
        ..WarmBudget::default()
    };
    let report = ContextPredictor::new()
        .predict(&task(&ada), &budget, &records, ts(5_000))
        .expect("predicts");
    assert!(
        report
            .working
            .iter()
            .all(|record| record.kind == MemoryKind::Working)
    );
    assert!(
        report
            .working
            .iter()
            .all(|record| record.status == rhizoma_domain::MemoryStatus::Active)
    );
}

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-12
}

fn enabled_config() -> WarmupConfig {
    WarmupConfig {
        enabled: true,
        ..WarmupConfig::default()
    }
}

#[test]
fn warmup_config_is_disabled_by_default_and_validated() {
    let config = WarmupConfig::default();
    assert!(!config.enabled);
    assert_eq!(config.top_k, DEFAULT_TOP_K);
    assert_eq!(config.decay, DEFAULT_DECAY);
    assert_eq!(config.context_window, DEFAULT_CONTEXT_WINDOW);
    assert_eq!(config.min_score, DEFAULT_MIN_SCORE);
    assert_eq!(config.validate(), Ok(()));

    for bad in [
        WarmupConfig {
            top_k: 0,
            ..enabled_config()
        },
        WarmupConfig {
            context_window: 0,
            ..enabled_config()
        },
        WarmupConfig {
            decay: 0.0,
            ..enabled_config()
        },
        WarmupConfig {
            decay: 1.5,
            ..enabled_config()
        },
        WarmupConfig {
            decay: f64::NAN,
            ..enabled_config()
        },
        WarmupConfig {
            min_score: f64::NAN,
            ..enabled_config()
        },
    ] {
        assert!(
            matches!(bad.validate(), Err(ContextError::InvalidConfiguration(_))),
            "warm-up config must be refused: {bad:?}"
        );
    }
}

#[test]
fn predictive_warmup_is_disabled_by_default_and_reads_nothing() {
    let ada = agent("agent:ada");
    let records = vec![record_with("r-recent", "content", 0.9, &[])];
    let report = predictive_warmup(
        &task(&ada),
        &enabled_budget(),
        &WarmupConfig::default(),
        None,
        &records,
        ts(5_000),
    )
    .expect("predicts");
    assert!(!report.enabled);
    assert!(report.items.is_empty());
    assert_eq!(report.text, "");
    assert_eq!(report.tokens_used, 0);
    assert_eq!(report.considered, 0);
    assert_eq!(report.warmed, 0);
    assert!(report.working.is_empty());

    // An enabled config still respects the disabled warm budget gate.
    let report = predictive_warmup(
        &task(&ada),
        &WarmBudget::default(),
        &enabled_config(),
        None,
        &records,
        ts(5_000),
    )
    .expect("predicts");
    assert!(!report.enabled);
    assert_eq!(report.warmed, 0);
}

#[test]
fn predictive_warmup_scores_activation_recency_and_adjacency() {
    let ada = agent("agent:ada");
    let mut local = task(&ada);
    local.recent = vec![id("r-fresh"), id("r-stale")];
    let config = enabled_config();

    let mut fresh = record_with("r-fresh", "last turn content", 0.2, &[]);
    fresh.updated_at = ts(5_000);
    let mut stale = record_with("r-stale", "last turn content", 0.2, &[]);
    stale.updated_at = ts(5_000 - 10 * WARM_DECAY_UNIT_MS);
    let adjacent = record_with("r-adjacent", "deploy runbook", 0.5, &["project:deploy"]);

    let fresh_score = predictive_score(&fresh, &local, &config, None, ts(5_000));
    let stale_score = predictive_score(&stale, &local, &config, None, ts(5_000));
    let adjacent_score = predictive_score(&adjacent, &local, &config, None, ts(5_000));

    assert!(close(fresh_score, 0.2 * 0.2 + 0.4 * 1.0));
    assert!(close(
        stale_score,
        0.2 * 0.2 + 0.4 * 1.0 * DEFAULT_DECAY.powf(10.0)
    ));
    assert!(fresh_score > stale_score, "age decays the activation term");
    assert!(close(adjacent_score, 0.2 * 0.5 + 0.4 * 0.0 + 0.4 * 1.0));
    assert!(
        adjacent_score > fresh_score,
        "task adjacency outranks a mediocre recent record"
    );

    // A future-dated record never inflates the score (age clamps at zero).
    local.recent.push(id("r-future"));
    let mut future = record_with("r-future", "last turn content", 0.9, &[]);
    future.updated_at = ts(9_000);
    assert!(close(
        predictive_score(&future, &local, &config, None, ts(5_000)),
        0.2 * 0.9 + 0.4 * 1.0
    ));
}

#[test]
fn feedback_weights_scale_the_prediction_signals() {
    let ada = agent("agent:ada");
    let mut local = task(&ada);
    local.recent = vec![id("r-recent")];
    let config = enabled_config();
    let adjacent = record_with("r-adjacent", "deploy runbook", 0.5, &["project:deploy"]);
    let mut recent = record_with("r-recent", "last turn content", 0.5, &[]);
    recent.updated_at = ts(5_000);

    let neutral = predictive_score(&adjacent, &local, &config, None, ts(5_000));
    assert!(close(
        predictive_score(
            &adjacent,
            &local,
            &config,
            Some(&FeedbackParams::NEUTRAL),
            ts(5_000)
        ),
        neutral
    ));

    let boosted = FeedbackParams {
        graph: 1.2,
        ..FeedbackParams::NEUTRAL
    };
    let boosted_score = predictive_score(&adjacent, &local, &config, Some(&boosted), ts(5_000));
    assert!(close(boosted_score, neutral + WARM_ADJACENCY_WEIGHT * 0.2));

    let halved = FeedbackParams {
        temporal: 0.5,
        ..FeedbackParams::NEUTRAL
    };
    let neutral_recent = predictive_score(&recent, &local, &config, None, ts(5_000));
    let halved_recent = predictive_score(&recent, &local, &config, Some(&halved), ts(5_000));
    assert!(close(
        halved_recent,
        neutral_recent - WARM_RECENCY_WEIGHT * 0.5
    ));
}

#[test]
fn predictive_warmup_respects_top_k_window_and_min_score() {
    let ada = agent("agent:ada");
    let records = vec![
        record_with("r-hi", "deploy runbook", 0.9, &["project:deploy"]),
        record_with("r-mid", "deploy notes", 0.5, &["project:deploy"]),
        record_with("r-low", "unrelated", 0.1, &[]),
        record_with("r-outside", "deploy legacy", 0.5, &["project:deploy"]),
    ];
    let config = WarmupConfig {
        enabled: true,
        top_k: 2,
        context_window: 3,
        min_score: 0.15,
        ..WarmupConfig::default()
    };
    let report = predictive_warmup(
        &task(&ada),
        &enabled_budget(),
        &config,
        None,
        &records,
        ts(5_000),
    )
    .expect("predicts");
    assert!(report.enabled);
    assert_eq!(
        report.considered, 3,
        "context_window bounds the candidate window"
    );
    assert_eq!(report.warmed, 2, "top_k bounds the warmed items");
    assert_eq!(report.skipped, 1);
    let ids: Vec<String> = report
        .items
        .iter()
        .map(|item| item.id.as_ref().expect("id").to_string())
        .collect();
    assert_eq!(ids, vec!["r-hi", "r-mid"]);
    assert!(
        report.items.iter().all(|item| item.score >= 0.15),
        "every warmed item clears min_score"
    );

    // A high min_score filters everything out without producing a packet.
    let strict = WarmupConfig {
        min_score: 1.0,
        ..config
    };
    let report = predictive_warmup(
        &task(&ada),
        &enabled_budget(),
        &strict,
        None,
        &records,
        ts(5_000),
    )
    .expect("predicts");
    assert_eq!(report.warmed, 0);
    assert_eq!(report.skipped, 3);
    assert!(report.items.is_empty());
}

#[test]
fn predictive_warmup_enforces_the_warm_budget() {
    let ada = agent("agent:ada");
    let records = vec![
        record_with("r-1", "deploy runbook", 0.9, &["project:deploy"]),
        record_with("r-2", "deploy notes", 0.8, &["project:deploy"]),
        record_with("r-3", "deploy log", 0.7, &["project:deploy"]),
    ];
    let budget = WarmBudget {
        enabled: true,
        max_records: 1,
        max_candidates: 2,
        ..WarmBudget::default()
    };
    let report = predictive_warmup(
        &task(&ada),
        &budget,
        &enabled_config(),
        None,
        &records,
        ts(5_000),
    )
    .expect("predicts");
    assert_eq!(report.considered, 2, "max_candidates caps the window too");
    assert_eq!(report.warmed, 1, "max_records caps the warmed items too");
    assert!(report.tokens_used <= budget.max_tokens);

    let long_records = vec![
        record_with("r-1", &"d".repeat(400), 0.9, &["project:deploy"]),
        record_with("r-2", &"e".repeat(400), 0.8, &["project:deploy"]),
    ];
    let tight = WarmBudget {
        enabled: true,
        max_tokens: 10,
        ..WarmBudget::default()
    };
    let report = predictive_warmup(
        &task(&ada),
        &tight,
        &enabled_config(),
        None,
        &long_records,
        ts(5_000),
    )
    .expect("predicts");
    assert!(report.tokens_used <= 10);
    assert!(report.truncated);
    assert!(report.warmed <= 1);
}

#[test]
fn predictive_warmup_writes_only_working_records_under_the_ttl() {
    let ada = agent("agent:ada");
    let records = vec![record_with("r-recent", "last turn content", 0.9, &[])];
    let budget = WarmBudget {
        enabled: true,
        write_working_memory: true,
        ttl_ms: 30_000,
        ..WarmBudget::default()
    };
    let report = predictive_warmup(
        &task(&ada),
        &budget,
        &enabled_config(),
        None,
        &records,
        ts(5_000),
    )
    .expect("predicts");
    assert_eq!(report.working.len(), 1);
    assert_eq!(report.working[0].kind, MemoryKind::Working);
    match &report.working[0].body {
        rhizoma_domain::KindBody::Working(body) => assert_eq!(body.ttl_ms, 30_000),
        other => panic!("unexpected body: {other:?}"),
    }
}

#[test]
fn warmup_metrics_measure_hits_precision_and_injected_prewarm_ms() {
    let ada = agent("agent:ada");
    let records = vec![
        record_with("r-hi", "deploy runbook", 0.9, &["project:deploy"]),
        record_with("r-mid", "deploy notes", 0.5, &["project:deploy"]),
    ];
    let report = predictive_warmup(
        &task(&ada),
        &enabled_budget(),
        &enabled_config(),
        None,
        &records,
        ts(5_000),
    )
    .expect("predicts");
    assert_eq!(report.warmed, 2);

    let mut metrics = WarmupMetrics::new(2);
    assert!(
        !metrics.record_run(&WarmReport::disabled(512)),
        "a disabled run is never recorded"
    );
    let empty = metrics.snapshot();
    assert_eq!(empty.runs, 0);
    assert_eq!(empty.prewarm_ms, 0);
    assert_eq!(empty.precision_at_k, 0.0);
    assert_eq!(metrics.hit_rate(), 0.0);

    assert!(metrics.record_run(&report));
    // The clock is injected: the caller reports the pre-warm duration.
    assert_eq!(metrics.record_timing(ts(1_000), ts(1_120)), 120);

    let snapshot = metrics.snapshot();
    assert_eq!(snapshot.runs, 1);
    assert_eq!(snapshot.warmed, 2);
    assert_eq!(snapshot.k, 2);
    assert_eq!(snapshot.prewarm_ms, 120);
    assert_eq!(snapshot.last_prewarm_ms, Some(120));
    assert_eq!(snapshot.hits, 0);
    assert_eq!(snapshot.misses, 2);
    assert_eq!(snapshot.precision_at_k, 0.0);
    assert_eq!(
        metrics.record_timing(ts(2_000), ts(1_900)),
        0,
        "clamped at zero"
    );
    assert_eq!(metrics.last_prewarm_ms(), Some(0));
    assert_eq!(metrics.prewarm_ms(), 120, "a backwards clock adds nothing");

    assert!(metrics.record_use(&id("r-hi")));
    assert!(!metrics.record_use(&id("r-hi")));
    assert!(!metrics.record_use(&id("never-warmed")));
    let snapshot = metrics.snapshot();
    assert_eq!(snapshot.hits, 1);
    assert_eq!(snapshot.misses, 1);
    assert_eq!(snapshot.hit_rate, 0.5);
    assert!(close(snapshot.precision_at_k, 0.5));
    assert_eq!(metrics.hits(), 1);
    assert_eq!(metrics.misses(), 1);
    assert_eq!(metrics.prewarm_ms(), 120);

    assert!(metrics.record_use(&id("r-mid")));
    assert_eq!(metrics.hit_rate(), 1.0);
    assert_eq!(metrics.precision_at_k(), 1.0);

    // precision@1 only counts the first warmed record.
    let mut top_one = WarmupMetrics::new(1);
    top_one.record_run(&report);
    top_one.record_use(&id("r-mid"));
    assert_eq!(top_one.precision_at_k(), 0.0);
    top_one.record_use(&id("r-hi"));
    assert_eq!(top_one.precision_at_k(), 1.0);
}

#[test]
fn predictive_warmup_is_deterministic() {
    let ada = agent("agent:ada");
    let records = vec![
        record_with("r-hi", "deploy runbook", 0.9, &["project:deploy"]),
        record_with("r-mid", "deploy notes", 0.5, &["project:deploy"]),
    ];
    let first = predictive_warmup(
        &task(&ada),
        &enabled_budget(),
        &enabled_config(),
        None,
        &records,
        ts(5_000),
    )
    .expect("predicts");
    let second = predictive_warmup(
        &task(&ada),
        &enabled_budget(),
        &enabled_config(),
        None,
        &records,
        ts(5_000),
    )
    .expect("predicts");
    assert_eq!(first, second);
    assert_eq!(
        serde_json::to_string(&first).expect("serializes"),
        serde_json::to_string(&second).expect("serializes")
    );
}

#[test]
fn predictive_warmup_refuses_an_invalid_config() {
    let ada = agent("agent:ada");
    let records = vec![record_with("r-recent", "content", 0.9, &[])];
    let bad = WarmupConfig {
        decay: 0.0,
        ..enabled_config()
    };
    assert!(matches!(
        predictive_warmup(
            &task(&ada),
            &enabled_budget(),
            &bad,
            None,
            &records,
            ts(5_000)
        ),
        Err(ContextError::InvalidConfiguration(_))
    ));
}

proptest! {
    #[test]
    fn predictive_warmup_is_deterministic_bounded_and_off_by_default(
        decay in 0.05f64..=1.0,
        min_score in 0.0f64..=1.0,
        top_k in 1usize..=8,
        context_window in 1usize..=8,
        importances in prop::collection::vec(0.0f64..=1.0, 1..10),
    ) {
        let ada = agent("agent:ada");
        let records: Vec<rhizoma_domain::MemoryRecord> = importances
            .iter()
            .enumerate()
            .map(|(index, importance)| {
                record_with(&format!("r-{index}"), "deploy the service", *importance, &[])
            })
            .collect();
        let config = WarmupConfig {
            enabled: true,
            top_k,
            decay,
            context_window,
            min_score,
        };
        let budget = enabled_budget();
        let first = predictive_warmup(&task(&ada), &budget, &config, None, &records, ts(5_000))
            .expect("predicts");
        let second = predictive_warmup(&task(&ada), &budget, &config, None, &records, ts(5_000))
            .expect("predicts");
        prop_assert_eq!(&first, &second);
        prop_assert!(first.considered <= context_window);
        prop_assert!(first.warmed <= top_k);
        prop_assert!(first.tokens_used <= budget.max_tokens);
        prop_assert!(first.items.iter().all(|item| item.score >= min_score - 1e-12));
        prop_assert_eq!(first.warmed + first.skipped, first.considered);

        let disabled = predictive_warmup(
            &task(&ada),
            &budget,
            &WarmupConfig::default(),
            None,
            &records,
            ts(5_000),
        )
        .expect("predicts");
        prop_assert!(!disabled.enabled);
        prop_assert!(disabled.items.is_empty());
        prop_assert_eq!(disabled.warmed, 0);
        prop_assert_eq!(disabled.tokens_used, 0);
    }
}
