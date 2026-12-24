//! Predictive warm-up (6.6): disabled by default, deterministic scoring policy,
//! bounded work, measurable metrics and working-memory writes under a TTL.

mod common;

use common::*;
use rhizoma_context::*;
use rhizoma_domain::{EntityKey, MemoryKind, Scope};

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

fn record_with(id_raw: &str, content: &str, importance: f64, entities: &[&str]) -> rhizoma_domain::MemoryRecord {
    let mut record =
        episodic_record(id_raw, content, Scope::Global, "agent:ada", 1_000);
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
    assert_eq!(
        metrics.snapshot().tokens_warmed,
        report.tokens_used
    );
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
    assert!(report.working.iter().all(|record| record.kind == MemoryKind::Working));
    assert!(report.working.iter().all(|record| record.status == rhizoma_domain::MemoryStatus::Active));
}
