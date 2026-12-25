//! Procedural memory and success-feedback contract (T34, S7), migrated from
//! `memory_procedural.py`, plus the bounded outcome proposals and revision
//! suggestions over the memory-engine record shape.

mod common;

use common::{agent, record, ts};
use rhizoma_domain::{MemoryKind, Scope, Timestamp};
use rhizoma_memory::{
    DEFAULT_CONFIDENCE_STEP, DEFAULT_IMPORTANCE_STEP, DEFAULT_REVISION_MIN_SUCCESS_RATE,
    DEFAULT_REVISION_MIN_TRIALS, MemoryError, MemoryResult, OutcomeConfig, Procedure,
    ProcedureMemory, RevisionConfig, RevisionReason, Step, propose_record_outcome, rank_procedures,
    record_outcome, success_rate, suggest_revisions,
};

fn stamp() -> Timestamp {
    ts(2_000_000)
}

fn later_stamp() -> Timestamp {
    ts(3_000_000)
}

fn step(order: i64, instruction: &str) -> Step {
    Step::new(order, instruction).expect("valid step")
}

fn make(id_raw: &str, name: &str) -> Procedure {
    Procedure::new(id_raw, name, vec![step(1, "do the thing")]).expect("valid procedure")
}

fn with_trials(procedure: Procedure, successes: u64, failures: u64) -> Procedure {
    procedure.with_counters(successes, failures)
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

fn ids_of(procedures: &[Procedure]) -> Vec<String> {
    procedures
        .iter()
        .map(|procedure| procedure.id().to_string())
        .collect()
}

// --- Step: construction and validation -------------------------------------------------

#[test]
fn step_validation_is_loud_and_preserves_order() {
    assert_eq!(
        configuration_error(Step::new(1, "")),
        "Step instruction must be a non-empty string, got \"\""
    );
    assert_eq!(
        configuration_error(Step::new(1, "   ")),
        "Step instruction must be a non-empty string, got \"   \""
    );
    assert_eq!(
        configuration_error(step(1, "x").with_tool("")),
        "Step tool must be a non-empty string or None, got \"\""
    );
    assert_eq!(
        configuration_error(step(1, "x").with_tool("   ")),
        "Step tool must be a non-empty string or None, got \"   \""
    );
    let plain = step(1, "do the thing");
    assert_eq!(plain.order(), 1);
    assert_eq!(plain.instruction(), "do the thing");
    assert_eq!(plain.tool(), None);
    let tooled = step(2, "commit").with_tool("git").expect("valid tool");
    assert_eq!(tooled.order(), 2);
    assert_eq!(tooled.tool(), Some("git"));
    // Any integer order is accepted, including negative values.
    assert_eq!(step(-3, "go").order(), -3);
}

// --- Procedure: construction and validation --------------------------------------------

#[test]
fn procedure_validation_is_loud() {
    assert_eq!(
        configuration_error(Procedure::new("", "x", vec![step(1, "a")])),
        "Procedure id must be a non-empty string, got \"\""
    );
    assert_eq!(
        configuration_error(Procedure::new("p", "   ", vec![step(1, "a")])),
        "Procedure name must be a non-empty string, got \"   \""
    );
    assert_eq!(
        configuration_error(Procedure::new("p", "x", Vec::new())),
        "Procedure steps must be a non-empty tuple of Step, got []"
    );
    assert_eq!(
        configuration_error(Procedure::new(
            "p",
            "x",
            vec![step(1, "first"), step(1, "again")]
        )),
        "Procedure steps must have unique order values, got duplicate order 1"
    );
    let procedure = make("p", "x");
    assert_eq!(
        configuration_error(
            procedure
                .clone()
                .with_tags(vec!["deploy".to_string(), "".to_string()])
        ),
        "Procedure tags must be a tuple of non-empty strings, got [\"deploy\", \"\"]"
    );
    let tagged = procedure
        .with_tags(vec!["deploy".to_string()])
        .expect("valid tags");
    assert_eq!(tagged.tags(), &["deploy".to_string()]);
}

#[test]
fn procedure_defaults_are_no_trials_and_no_stamps() {
    let procedure = make("p", "the procedure");
    assert!(procedure.tags().is_empty());
    assert_eq!(procedure.created_at(), None);
    assert_eq!((procedure.successes(), procedure.failures()), (0, 0));
    assert_eq!(procedure.last_outcome_at(), None);
}

#[test]
fn procedure_steps_keep_their_given_tuple_order() {
    let steps = vec![step(2, "second"), step(1, "first")];
    let procedure = Procedure::new("p", "x", steps.clone()).expect("valid procedure");
    assert_eq!(procedure.steps(), steps.as_slice());
}

// --- record_outcome: the success-feedback surface --------------------------------------

#[test]
fn record_outcome_success_bumps_exactly_one_and_stamps_now() {
    let procedure = with_trials(make("p", "the procedure"), 3, 1);
    let result = record_outcome(std::slice::from_ref(&procedure), "p", true, stamp())
        .expect("outcome recorded");
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].successes(), 4);
    assert_eq!(result[0].failures(), 1);
    assert_eq!(result[0].last_outcome_at(), Some(stamp()));
    // The input is never mutated and the result is a new value.
    assert_eq!(procedure.successes(), 3);
    assert_eq!(procedure.failures(), 1);
    assert_eq!(procedure.last_outcome_at(), None);
    assert_ne!(result[0], procedure);

    let failed = record_outcome(std::slice::from_ref(&procedure), "p", false, stamp())
        .expect("outcome recorded");
    assert_eq!(failed[0].failures(), 2);
    assert_eq!(failed[0].successes(), 3);
    assert_eq!(failed[0].last_outcome_at(), Some(stamp()));
}

#[test]
fn record_outcome_is_not_idempotent_every_call_is_one_trial() {
    let procedure = make("p", "the procedure");
    let once =
        record_outcome(std::slice::from_ref(&procedure), "p", true, stamp()).expect("first trial");
    assert_eq!(once[0].successes(), 1);
    let twice = record_outcome(&once, "p", true, stamp()).expect("second trial");
    assert_eq!(twice[0].successes(), 2);
    assert_eq!(twice[0].failures(), 0);
    // The stamp is overwritten by the latest trial's injected now.
    let thrice = record_outcome(&twice, "p", false, later_stamp()).expect("third trial");
    assert_eq!(thrice[0].successes(), 2);
    assert_eq!(thrice[0].failures(), 1);
    assert_eq!(thrice[0].last_outcome_at(), Some(later_stamp()));
}

#[test]
fn record_outcome_leaves_other_procedures_untouched() {
    let a = make("a", "first");
    let b = make("b", "second");
    let result = record_outcome(&[a.clone(), b], "b", true, stamp()).expect("outcome recorded");
    assert_eq!(result[0], a);
    assert_eq!(result[1].successes(), 1);
    assert_eq!(result[1].last_outcome_at(), Some(stamp()));
}

#[test]
fn record_outcome_unknown_and_duplicate_ids_are_refused() {
    let p = make("p", "the procedure");
    assert_eq!(
        configuration_error(record_outcome(
            std::slice::from_ref(&p),
            "nope",
            true,
            stamp()
        )),
        "record_outcome: unknown procedure id \"nope\""
    );
    assert_eq!(
        configuration_error(record_outcome(std::slice::from_ref(&p), "", true, stamp())),
        "record_outcome: procedure_id must be a non-empty string, got \"\""
    );
    assert_eq!(
        configuration_error(record_outcome(
            std::slice::from_ref(&p),
            "   ",
            true,
            stamp()
        )),
        "record_outcome: procedure_id must be a non-empty string, got \"   \""
    );
    let duplicates = [make("x", "one"), make("x", "two")];
    assert_eq!(
        configuration_error(record_outcome(&duplicates, "x", true, stamp())),
        "record_outcome: duplicate procedure id \"x\"; procedure ids must be unique"
    );

    // A duplicate of another id does not block a unique target.
    let duplicated_other = [make("x", "one"), make("x", "two"), make("keep", "three")];
    let result =
        record_outcome(&duplicated_other, "keep", true, stamp()).expect("unique target resolves");
    assert_eq!(result[2].successes(), 1);
    assert_eq!(result[0], duplicated_other[0]);
    assert_eq!(result[1], duplicated_other[1]);
}

// --- success_rate: the boundaries ------------------------------------------------------

#[test]
fn success_rate_boundaries() {
    assert_close(success_rate(&make("p", "x")), 0.0);
    assert_close(success_rate(&with_trials(make("p", "x"), 5, 0)), 1.0);
    assert_close(success_rate(&with_trials(make("p", "x"), 0, 4)), 0.0);
    assert_close(success_rate(&with_trials(make("p", "x"), 3, 1)), 0.75);
    assert_close(success_rate(&with_trials(make("p", "x"), 8, 1)), 8.0 / 9.0);
}

// --- rank_procedures: matching, tie-breaks and the total order -------------------------

#[test]
fn rank_procedures_matches_on_keyword_overlap() {
    let rollback = Procedure::new(
        "rollback",
        "Roll back the deploy",
        vec![step(1, "Restore the previous deploy image.")],
    )
    .expect("valid procedure")
    .with_tags(vec!["deploy".to_string(), "rollback".to_string()])
    .expect("valid tags");
    let canary = Procedure::new(
        "canary",
        "Canary the deploy",
        vec![step(1, "Watch the canary health probes.")],
    )
    .expect("valid procedure")
    .with_tags(vec!["deploy".to_string(), "canary".to_string()])
    .expect("valid tags");
    let logs = Procedure::new(
        "logs",
        "Rotate the service logs",
        vec![step(1, "Compress yesterday's log files.")],
    )
    .expect("valid procedure")
    .with_tags(vec!["logging".to_string()])
    .expect("valid tags");
    let ranked = rank_procedures(&[logs, canary, rollback], Some("deploy rollback"), None)
        .expect("ranking succeeds");
    assert_eq!(ids_of(&ranked), vec!["rollback", "canary", "logs"]);
}

#[test]
fn rank_procedures_tie_breaks_are_success_rate_then_id() {
    let twin_b = with_trials(
        make("twin-b", "Deploy the service")
            .with_tags(vec!["deploy".to_string()])
            .expect("valid tags"),
        1,
        1,
    );
    let twin_a = with_trials(
        make("twin-a", "Deploy the tool")
            .with_tags(vec!["deploy".to_string()])
            .expect("valid tags"),
        1,
        1,
    );
    let ranked = rank_procedures(&[twin_b, twin_a], Some("deploy"), None).expect("ranking");
    assert_eq!(ids_of(&ranked), vec!["twin-a", "twin-b"]);

    let good = with_trials(
        make("z-good", "Deploy the service")
            .with_tags(vec!["deploy".to_string()])
            .expect("valid tags"),
        9,
        1,
    );
    let poor = with_trials(
        make("a-poor", "Deploy the tool")
            .with_tags(vec!["deploy".to_string()])
            .expect("valid tags"),
        1,
        9,
    );
    let ranked = rank_procedures(&[poor, good], Some("deploy"), None).expect("ranking");
    assert_eq!(ids_of(&ranked), vec!["z-good", "a-poor"]);
}

#[test]
fn rank_procedures_without_a_query_is_the_tie_break_order() {
    let no_trials = make("b-no-trials", "One")
        .with_tags(vec!["x".to_string()])
        .expect("valid tags");
    let half = with_trials(
        make("a-half", "Two")
            .with_tags(vec!["y".to_string()])
            .expect("valid tags"),
        1,
        1,
    );
    let perfect = with_trials(
        make("c-perfect", "Three")
            .with_tags(vec!["z".to_string()])
            .expect("valid tags"),
        2,
        0,
    );
    let ranked =
        rank_procedures(&[no_trials, half, perfect], None, None).expect("ranking succeeds");
    assert_eq!(ids_of(&ranked), vec!["c-perfect", "a-half", "b-no-trials"]);

    assert_eq!(
        configuration_error(rank_procedures(&[], Some(""), None)),
        "rank_procedures needs a non-empty query string or None, got \"\""
    );
    assert_eq!(
        configuration_error(rank_procedures(&[], Some("   "), None)),
        "rank_procedures needs a non-empty query string or None, got \"   \""
    );
}

#[test]
fn rank_procedures_limit_truncates() {
    let procedures: Vec<Procedure> = (0..5)
        .map(|index| {
            make(&format!("p{index}"), &format!("procedure {index}"))
                .with_tags(vec!["deploy".to_string()])
                .expect("valid tags")
        })
        .collect();
    assert_eq!(
        rank_procedures(&procedures, Some("deploy"), None)
            .expect("ranking")
            .len(),
        5
    );
    let limited = rank_procedures(&procedures, Some("deploy"), Some(2)).expect("ranking");
    assert_eq!(ids_of(&limited), vec!["p0", "p1"]);
    assert!(
        rank_procedures(&procedures, Some("deploy"), Some(0))
            .expect("ranking")
            .is_empty()
    );
}

#[test]
fn rank_procedures_is_total_regardless_of_insertion_order() {
    let a = with_trials(
        make("a-proc", "Deploy the service")
            .with_tags(vec!["deploy".to_string()])
            .expect("valid tags"),
        2,
        1,
    );
    let b = with_trials(
        make("b-proc", "Deploy the tool")
            .with_tags(vec!["deploy".to_string()])
            .expect("valid tags"),
        2,
        1,
    );
    let c = with_trials(
        make("c-proc", "Rotate the logs")
            .with_tags(vec!["logging".to_string()])
            .expect("valid tags"),
        1,
        3,
    );
    let forward =
        rank_procedures(&[a.clone(), b.clone(), c.clone()], Some("deploy"), None).expect("rank");
    let backward = rank_procedures(&[c, b, a], Some("deploy"), None).expect("rank");
    assert_eq!(forward, backward);
    assert_eq!(ids_of(&forward), vec!["a-proc", "b-proc", "c-proc"]);
}

#[test]
fn rank_procedures_matching_ignores_stopwords_and_case() {
    let procedure = Procedure::new(
        "p",
        "Roll Back The Deploy",
        vec![step(1, "The service is down.")],
    )
    .expect("valid procedure")
    .with_tags(vec!["deploy".to_string()])
    .expect("valid tags");
    let ranked = rank_procedures(
        std::slice::from_ref(&procedure),
        Some("the ROLL BACK"),
        None,
    )
    .expect("ranking");
    assert_eq!(ids_of(&ranked), vec!["p"]);
    // A query whose tokens are all stopwords matches nothing but is still ranked.
    let ranked =
        rank_procedures(std::slice::from_ref(&procedure), Some("the and of"), None).expect("rank");
    assert_eq!(ranked, vec![procedure]);
}

#[test]
fn rank_procedures_empty_and_bad_inputs() {
    assert!(
        rank_procedures(&[], None, None)
            .expect("empty ranking")
            .is_empty()
    );
    assert!(
        rank_procedures(&[], Some("deploy"), Some(3))
            .expect("empty ranking")
            .is_empty()
    );
}

#[test]
fn functions_never_mutate_their_input() {
    let a = with_trials(make("a", "deploy the service"), 1, 0);
    let b = with_trials(make("b", "rotate the logs"), 0, 2);
    let procedures = vec![a.clone(), b.clone()];
    let _ = rank_procedures(&procedures, Some("deploy"), Some(2)).expect("rank");
    let _ = record_outcome(&procedures, "a", true, stamp()).expect("record");
    let _ = success_rate(&a);
    assert_eq!(procedures, vec![a.clone(), b.clone()]);
    assert_eq!((a.successes(), a.failures()), (1, 0));
    assert_eq!((b.successes(), b.failures()), (0, 2));
}

// --- the ProcedureMemory container -----------------------------------------------------

#[test]
fn procedure_memory_container_is_immutable_and_curates_explicitly() {
    let empty = ProcedureMemory::empty();
    assert_eq!(empty.len(), 0);
    assert!(empty.is_empty());
    assert_eq!(ProcedureMemory::default(), empty);

    let procedure = make("x", "Deploy the service")
        .with_tags(vec!["deploy".to_string()])
        .expect("valid tags");
    let added = empty.add(procedure.clone()).expect("add succeeds");
    assert_eq!(empty.len(), 0);
    assert_eq!(added.len(), 1);
    assert_eq!(
        configuration_error(added.add(make("x", "Other"))),
        "duplicate procedure id \"x\"; procedure ids must be unique"
    );
    let recorded = added.record_outcome("x", true, stamp()).expect("record");
    assert_eq!(recorded.procedures()[0].successes(), 1);
    assert_eq!(recorded.procedures()[0].last_outcome_at(), Some(stamp()));
    assert_eq!(added.procedures()[0].successes(), 0);
    assert_eq!(
        configuration_error(ProcedureMemory::new(vec![
            make("x", "One"),
            make("x", "Two")
        ])),
        "duplicate procedure id \"x\"; procedure ids must be unique"
    );

    let other = make("y", "Rotate the logs")
        .with_tags(vec!["logging".to_string()])
        .expect("valid tags");
    let both = added.add(other).expect("add succeeds");
    let ranked = both.rank(Some("deploy"), None).expect("ranking");
    assert_eq!(ids_of(&ranked), vec!["x", "y"]);
    assert_eq!(
        both.best(Some("deploy"))
            .expect("best query")
            .expect("one procedure")
            .id(),
        "x"
    );
    // The ranking is total, so the zero-overlap procedure still returns.
    assert_eq!(
        both.best(Some("nothing-matches-here"))
            .expect("best query")
            .expect("one procedure")
            .id(),
        "x"
    );
    assert_eq!(
        ProcedureMemory::empty()
            .best(Some("deploy"))
            .expect("query"),
        None
    );
}

// --- memory-engine record integration --------------------------------------------------

#[test]
fn procedure_from_record_maps_kind_c_records() {
    let ada = agent("agent:ada");
    let mut kind_c = record(
        MemoryKind::Procedural,
        "rec-proc",
        Scope::Private(ada.clone()),
        &ada,
        ts(1_000),
    );
    kind_c.tags.insert("deploy".to_string());
    let procedure = Procedure::from_record(&kind_c).expect("procedural record maps");
    assert_eq!(procedure.id(), "rec-proc");
    assert_eq!(procedure.name(), kind_c.content);
    assert_eq!(procedure.steps().len(), 1);
    assert_eq!(procedure.steps()[0].order(), 1);
    assert_eq!(procedure.steps()[0].instruction(), "step one");
    assert_eq!(procedure.tags(), &["deploy".to_string()]);
    assert_eq!(procedure.created_at(), Some(ts(1_000)));
    assert_eq!((procedure.successes(), procedure.failures()), (0, 0));
    assert_eq!(procedure.last_outcome_at(), None);

    let semantic = record(
        MemoryKind::Semantic,
        "rec-semantic",
        Scope::Private(ada.clone()),
        &ada,
        ts(1_000),
    );
    assert_eq!(
        configuration_error(Procedure::from_record(&semantic)),
        "Procedure::from_record needs a Procedural record, got semantic"
    );
}

#[test]
fn outcome_config_defaults_are_stated_priors() {
    assert_eq!(DEFAULT_CONFIDENCE_STEP, 0.05);
    assert_eq!(DEFAULT_IMPORTANCE_STEP, 0.05);
    let config = OutcomeConfig::default();
    assert_eq!(config.confidence_step, DEFAULT_CONFIDENCE_STEP);
    assert_eq!(config.importance_step, DEFAULT_IMPORTANCE_STEP);
    assert_eq!(DEFAULT_REVISION_MIN_TRIALS, 3);
    assert_eq!(DEFAULT_REVISION_MIN_SUCCESS_RATE, 0.5);
    let revision = RevisionConfig::default();
    assert_eq!(revision.min_trials, DEFAULT_REVISION_MIN_TRIALS);
    assert_eq!(revision.min_success_rate, DEFAULT_REVISION_MIN_SUCCESS_RATE);
}

#[test]
fn outcome_proposal_is_bounded_reversible_and_provenance_preserving() {
    let ada = agent("agent:ada");
    let mut kind_c = record(
        MemoryKind::Procedural,
        "rec-outcome",
        Scope::Private(ada.clone()),
        &ada,
        ts(1_000),
    );
    kind_c.confidence = 0.7;
    kind_c.importance = 0.5;
    kind_c.validate().expect("valid record");

    let proposal = propose_record_outcome(&kind_c, true, stamp(), &OutcomeConfig::default())
        .expect("proposal");
    assert_eq!(proposal.record_id, kind_c.id);
    assert!(proposal.success);
    assert_eq!(proposal.at, stamp());
    assert_close(proposal.confidence_before, 0.7);
    assert_close(proposal.confidence_after, 0.75);
    assert_close(proposal.importance_before, 0.5);
    assert_close(proposal.importance_after, 0.55);
    assert_eq!(proposal.provenance, kind_c.provenance);
    assert_close(kind_c.confidence, 0.7);
    assert_close(kind_c.importance, 0.5);
    // Deterministic: the same inputs give the same proposal.
    assert_eq!(
        propose_record_outcome(&kind_c, true, stamp(), &OutcomeConfig::default())
            .expect("proposal"),
        proposal
    );

    let applied = proposal.apply(&kind_c).expect("apply succeeds");
    assert_close(applied.confidence, proposal.confidence_after);
    assert_close(applied.importance, proposal.importance_after);
    assert_eq!(applied.provenance, kind_c.provenance);
    assert_eq!(applied.id, kind_c.id);
    assert_eq!(applied.body, kind_c.body);
    assert_eq!(applied.updated_at, kind_c.updated_at);
    assert_eq!(applied.created_at, kind_c.created_at);
    applied.validate().expect("applied record stays valid");

    let reverted = proposal.revert(&applied).expect("revert succeeds");
    assert_eq!(reverted, kind_c);

    // A proposal never applies to a different record.
    let other = record(
        MemoryKind::Procedural,
        "rec-other",
        Scope::Private(ada.clone()),
        &ada,
        ts(1_000),
    );
    assert!(
        configuration_error(proposal.apply(&other))
            .contains("outcome proposal targets record rec-outcome")
    );

    // ... nor over a record whose provenance changed after the proposal.
    let mut altered = kind_c.clone();
    altered.provenance.source.store = Some("other".to_string());
    altered.validate().expect("altered record valid");
    assert!(
        configuration_error(proposal.apply(&altered)).contains("stale"),
        "a changed provenance refuses the stale proposal"
    );
}

#[test]
fn outcome_proposal_clamps_at_bounds_and_refuses_non_procedural() {
    let ada = agent("agent:ada");
    let mut high = record(
        MemoryKind::Procedural,
        "rec-high",
        Scope::Private(ada.clone()),
        &ada,
        ts(1_000),
    );
    high.confidence = 0.99;
    high.importance = 0.99;
    let proposal =
        propose_record_outcome(&high, true, stamp(), &OutcomeConfig::default()).expect("proposal");
    assert_eq!(proposal.confidence_after, 1.0);
    assert_eq!(proposal.importance_after, 1.0);

    let mut low = record(
        MemoryKind::Procedural,
        "rec-low",
        Scope::Private(ada.clone()),
        &ada,
        ts(1_000),
    );
    low.confidence = 0.01;
    low.importance = 0.02;
    let proposal =
        propose_record_outcome(&low, false, stamp(), &OutcomeConfig::default()).expect("proposal");
    assert_eq!(proposal.confidence_after, 0.0);
    assert_eq!(proposal.importance_after, 0.0);
    assert_eq!(
        proposal
            .revert(&proposal.apply(&low).expect("apply"))
            .expect("revert"),
        low
    );

    // A zero step is valid and yields an exact no-op proposal.
    let noop = OutcomeConfig::new(0.0, 0.0).expect("zero steps valid");
    let proposal = propose_record_outcome(&high, false, stamp(), &noop).expect("proposal");
    assert_close(proposal.confidence_after, high.confidence);
    assert_close(proposal.importance_after, high.importance);

    let semantic = record(
        MemoryKind::Semantic,
        "rec-semantic",
        Scope::Private(ada.clone()),
        &ada,
        ts(1_000),
    );
    assert_eq!(
        configuration_error(propose_record_outcome(
            &semantic,
            true,
            stamp(),
            &OutcomeConfig::default()
        )),
        "propose_record_outcome needs a Procedural record, got semantic"
    );
    assert_eq!(
        configuration_error(OutcomeConfig::new(-0.1, 0.05)),
        "OutcomeConfig confidence_step must be a finite number within [0.0, 1.0], got -0.1"
    );
    assert_eq!(
        configuration_error(OutcomeConfig::new(0.05, 1.5)),
        "OutcomeConfig importance_step must be a finite number within [0.0, 1.0], got 1.5"
    );
    assert!(configuration_error(OutcomeConfig::new(0.05, f64::NAN)).contains("importance_step"));
}

#[test]
fn revision_suggestions_are_deterministic_and_bounded() {
    let good = with_trials(make("good", "Deploy the service"), 5, 0);
    let poor = with_trials(make("poor", "Deploy the tool"), 1, 4);
    let none = with_trials(make("none", "Deploy nothing"), 0, 3);
    let untried = make("untried", "Deploy later");
    let short = with_trials(make("short", "Deploy twice"), 0, 2);

    let procedures = vec![
        good.clone(),
        poor.clone(),
        none.clone(),
        untried.clone(),
        short.clone(),
    ];
    let forward = suggest_revisions(&procedures, &RevisionConfig::default()).expect("suggestions");
    let backward = suggest_revisions(
        &procedures.iter().rev().cloned().collect::<Vec<_>>(),
        &RevisionConfig::default(),
    )
    .expect("suggestions");
    assert_eq!(forward, backward);
    assert_eq!(
        forward
            .iter()
            .map(|suggestion| suggestion.procedure_id.as_str())
            .collect::<Vec<_>>(),
        vec!["none", "poor"]
    );
    let none_entry = &forward[0];
    assert_eq!(none_entry.reason, RevisionReason::NoSuccess);
    assert_eq!(none_entry.reason.as_str(), "no_success");
    assert_eq!((none_entry.successes, none_entry.failures), (0, 3));
    assert_close(none_entry.success_rate, 0.0);
    assert_eq!(none_entry.steps_to_review, vec![1]);
    let poor_entry = &forward[1];
    assert_eq!(poor_entry.reason, RevisionReason::HighFailureRate);
    assert_eq!(poor_entry.reason.as_str(), "high_failure_rate");
    assert_eq!((poor_entry.successes, poor_entry.failures), (1, 4));
    assert_close(poor_entry.success_rate, 0.2);
    assert_eq!(poor_entry.steps_to_review, vec![1]);

    // The container delegates to the same pure function.
    let memory = ProcedureMemory::new(vec![poor, none]).expect("unique ids");
    assert_eq!(
        memory
            .revision_suggestions(&RevisionConfig::default())
            .expect("suggestions"),
        forward
    );

    // Revision review keeps the caller's explicit step order.
    let ordered = with_trials(
        Procedure::new("ordered", "two steps", vec![step(7, "a"), step(3, "b")])
            .expect("valid procedure"),
        0,
        3,
    );
    let suggestions =
        suggest_revisions(&[ordered], &RevisionConfig::default()).expect("suggestions");
    assert_eq!(suggestions[0].steps_to_review, vec![7, 3]);

    assert_eq!(
        configuration_error(suggest_revisions(
            &[],
            &RevisionConfig {
                min_trials: 0,
                ..Default::default()
            }
        )),
        "RevisionConfig min_trials must be a positive integer, got 0"
    );
    assert_eq!(
        configuration_error(suggest_revisions(
            &[],
            &RevisionConfig {
                min_success_rate: 1.5,
                ..Default::default()
            }
        )),
        "RevisionConfig min_success_rate must be a finite number within [0.0, 1.0], got 1.5"
    );
}
