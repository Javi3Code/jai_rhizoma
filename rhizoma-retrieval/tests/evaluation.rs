//! Behaviour tests of the longitudinal evaluation helper
//! (`rhizoma_retrieval::evaluation`, task T5, S1).
//!
//! Every scenario is a synthetic caller-labelled fixture for ONE stable query;
//! no production-corpus claim is made or implied.

use rhizoma_retrieval::RetrievalError;
use rhizoma_retrieval::evaluation::{
    Checkpoint, CheckpointEvaluation, FactLabel, FactLabelEntry, evaluate_checkpoints,
};

fn label(id: &str, fact: FactLabel) -> FactLabelEntry {
    FactLabelEntry {
        id: id.to_string(),
        label: fact,
    }
}

fn checkpoint(
    at_ms: i64,
    hits: &[&str],
    supplied_tokens: u64,
    labels: Vec<FactLabelEntry>,
) -> Checkpoint {
    Checkpoint {
        at_ms,
        hits: hits.iter().map(|h| h.to_string()).collect(),
        supplied_tokens,
        labels,
    }
}

fn ratio(evals: &[CheckpointEvaluation], idx: usize) -> Option<f64> {
    evals[idx].recall_at_k
}

/// The documented synthetic fixture: four chronological checkpoints of one
/// stable query with changing labels, a duplicate hit, a retired fact and a
/// forgotten fact. Every count and rate below is derived by hand from the
/// fixture, never from the implementation.
#[test]
fn multi_checkpoint_fixture_reports_known_counts_and_rates() {
    let checkpoints = vec![
        // cp1: four relevant facts (m1, m2, m3, m5); m2 duplicated at rank 4;
        // m4 irrelevant; m5 relevant but not returned; m6 contradictory.
        checkpoint(
            1000,
            &["m1", "m2", "m3", "m2", "m4"],
            2000,
            vec![
                label("m1", FactLabel::Relevant),
                label("m2", FactLabel::Relevant),
                label("m3", FactLabel::Relevant),
                label("m4", FactLabel::Irrelevant),
                label("m5", FactLabel::Relevant),
                label("m6", FactLabel::Contradictory),
            ],
        ),
        // cp2: labels change — m2 now irrelevant, m3 now retired; m6 (a
        // contradictory hit) is returned inside k.
        checkpoint(
            2000,
            &["m1", "m5", "m6"],
            1000,
            vec![
                label("m1", FactLabel::Relevant),
                label("m2", FactLabel::Irrelevant),
                label("m3", FactLabel::Retired),
                label("m5", FactLabel::Relevant),
                label("m6", FactLabel::Contradictory),
            ],
        ),
        // cp3: m5 duplicated at rank 2 (occupies a position, counts once);
        // zero supplied tokens.
        checkpoint(
            3000,
            &["m5", "m5", "m1"],
            0,
            vec![
                label("m1", FactLabel::Relevant),
                label("m2", FactLabel::Irrelevant),
                label("m3", FactLabel::Retired),
                label("m5", FactLabel::Relevant),
                label("m6", FactLabel::Contradictory),
            ],
        ),
        // cp4: m1 (still labelled relevant) is no longer returned — forgotten.
        checkpoint(
            4000,
            &["m5"],
            500,
            vec![
                label("m1", FactLabel::Relevant),
                label("m2", FactLabel::Irrelevant),
                label("m3", FactLabel::Retired),
                label("m5", FactLabel::Relevant),
                label("m6", FactLabel::Contradictory),
            ],
        ),
    ];

    let evals = evaluate_checkpoints(&checkpoints, 3).expect("valid input");
    assert_eq!(evals.len(), 4);

    // cp1: top-3 positions are m1, m2, m3 — all relevant. recall 3/4; no
    // contradictory hit; density 3 * 1000 / 2000 = 1.5; no prior checkpoint.
    assert_eq!(evals[0].at_ms, 1000);
    assert_eq!(evals[0].k, 3);
    assert_eq!(evals[0].supplied_tokens, 2000);
    assert_eq!(evals[0].distinct_hits_at_k, 3);
    assert_eq!(evals[0].relevant_at_k, 3);
    assert_eq!(evals[0].contradictory_at_k, 0);
    assert_eq!(evals[0].relevant_total, 4);
    assert_eq!(ratio(&evals, 0), Some(0.75));
    assert_eq!(evals[0].contradiction_rate, Some(0.0));
    assert_eq!(evals[0].still_relevant_facts, 0);
    assert_eq!(evals[0].forgotten_facts, 0);
    assert_eq!(evals[0].forgetting_rate, None);
    assert_eq!(evals[0].relevant_per_1k_tokens, Some(1.5));

    // cp2: top-3 are m1, m5, m6 — two relevant, one contradictory.
    // recall 2/2; contradiction rate 1/3; forgetting: previously recovered
    // {m1, m2, m3, m4}, still relevant now only {m1} (m2 irrelevant, m3
    // retired, m4 irrelevant), m1 still returned -> 0/1. density 2 * 1000 / 1000.
    assert_eq!(evals[1].distinct_hits_at_k, 3);
    assert_eq!(evals[1].relevant_at_k, 2);
    assert_eq!(evals[1].contradictory_at_k, 1);
    assert_eq!(evals[1].relevant_total, 2);
    assert_eq!(ratio(&evals, 1), Some(1.0));
    assert_eq!(evals[1].contradiction_rate, Some(1.0 / 3.0));
    assert_eq!(evals[1].still_relevant_facts, 1);
    assert_eq!(evals[1].forgotten_facts, 0);
    assert_eq!(evals[1].forgetting_rate, Some(0.0));
    assert_eq!(evals[1].relevant_per_1k_tokens, Some(2.0));

    // cp3: positions [m5, m5, m1] -> two distinct hits, both relevant; the
    // duplicate occupies a position but never inflates the score. Zero tokens
    // -> density None. Forgetting: previously recovered {m1, m5, m6}; still
    // relevant {m1, m5} (m6 contradictory), both returned -> 0/2.
    assert_eq!(evals[2].distinct_hits_at_k, 2);
    assert_eq!(evals[2].relevant_at_k, 2);
    assert_eq!(evals[2].contradictory_at_k, 0);
    assert_eq!(evals[2].relevant_total, 2);
    assert_eq!(ratio(&evals, 2), Some(1.0));
    assert_eq!(evals[2].contradiction_rate, Some(0.0));
    assert_eq!(evals[2].still_relevant_facts, 2);
    assert_eq!(evals[2].forgotten_facts, 0);
    assert_eq!(evals[2].forgetting_rate, Some(0.0));
    assert_eq!(evals[2].relevant_per_1k_tokens, None);

    // cp4: only m5 returned. recall 1/2; forgetting: previously recovered
    // {m5, m1}, both still relevant, m1 no longer returned -> 1/2.
    // density 1 * 1000 / 500 = 2.0.
    assert_eq!(evals[3].distinct_hits_at_k, 1);
    assert_eq!(evals[3].relevant_at_k, 1);
    assert_eq!(evals[3].contradictory_at_k, 0);
    assert_eq!(evals[3].relevant_total, 2);
    assert_eq!(ratio(&evals, 3), Some(0.5));
    assert_eq!(evals[3].contradiction_rate, Some(0.0));
    assert_eq!(evals[3].still_relevant_facts, 2);
    assert_eq!(evals[3].forgotten_facts, 1);
    assert_eq!(evals[3].forgetting_rate, Some(0.5));
    assert_eq!(evals[3].relevant_per_1k_tokens, Some(2.0));

    // No ratio is ever non-finite.
    for e in &evals {
        for value in [
            e.recall_at_k,
            e.contradiction_rate,
            e.forgetting_rate,
            e.relevant_per_1k_tokens,
        ]
        .into_iter()
        .flatten()
        {
            assert!(value.is_finite(), "non-finite ratio at {}", e.at_ms);
        }
    }
}

#[test]
fn duplicates_occupy_positions_and_never_pull_in_hits_beyond_k() {
    // Ranked input [a, a, b] with k = 2: the duplicate occupies position 2, so
    // only {a} is evaluated — b at position 3 is never pulled in, and the
    // duplicate never inflates the relevant count.
    let checkpoints = vec![checkpoint(
        100,
        &["a", "a", "b"],
        1000,
        vec![
            label("a", FactLabel::Relevant),
            label("b", FactLabel::Relevant),
        ],
    )];
    let evals = evaluate_checkpoints(&checkpoints, 2).expect("valid input");
    assert_eq!(evals[0].distinct_hits_at_k, 1);
    assert_eq!(evals[0].relevant_at_k, 1);
    assert_eq!(evals[0].relevant_total, 2);
    assert_eq!(ratio(&evals, 0), Some(0.5));
    // With k = 3 all three positions are evaluated: still two distinct hits.
    let evals = evaluate_checkpoints(&checkpoints, 3).expect("valid input");
    assert_eq!(evals[0].distinct_hits_at_k, 2);
    assert_eq!(evals[0].relevant_at_k, 2);
    assert_eq!(ratio(&evals, 0), Some(1.0));
}

#[test]
fn contradictory_hits_beyond_k_are_not_counted() {
    let checkpoints = vec![checkpoint(
        100,
        &["c1", "c2"],
        1000,
        vec![
            label("c1", FactLabel::Relevant),
            label("c2", FactLabel::Contradictory),
        ],
    )];
    let evals = evaluate_checkpoints(&checkpoints, 1).expect("valid input");
    assert_eq!(evals[0].contradictory_at_k, 0);
    assert_eq!(evals[0].contradiction_rate, Some(0.0));
    let evals = evaluate_checkpoints(&checkpoints, 2).expect("valid input");
    assert_eq!(evals[0].contradictory_at_k, 1);
    assert_eq!(evals[0].contradiction_rate, Some(0.5));
}

#[test]
fn forgetting_uses_the_same_cutoff_and_requires_relevance_at_both_instants() {
    use FactLabel::{Irrelevant, Relevant};
    let prior = checkpoint(
        1,
        &["a", "b", "c", "d"],
        1000,
        vec![
            label("a", Relevant),
            label("b", Irrelevant),
            label("d", Relevant),
        ],
    );
    // b only became relevant now, c was unlabelled, d was below the cutoff.
    // Only a was recovered and relevant; it slipped below the cutoff.
    let current = checkpoint(
        2,
        &["x", "x", "x", "a"],
        1000,
        ["a", "b", "c", "d"].map(|id| label(id, Relevant)).into(),
    );
    let rows = evaluate_checkpoints(&[prior, current], 3).unwrap();
    assert_eq!(rows[0].relevant_at_k, 1);
    assert_eq!(rows[1].relevant_at_k, 0);
    assert_eq!(rows[1].still_relevant_facts, 1);
    assert_eq!(rows[1].forgotten_facts, 1);
    assert_eq!(rows[1].forgetting_rate, Some(1.0));
}

#[test]
fn forgetting_excludes_retired_facts() {
    // b is recovered at cp1 and gone at cp2. If b is retired at cp2 it is
    // excluded from the forgetting denominator; if it is still labelled
    // relevant it counts as forgotten.
    let retired = vec![
        checkpoint(
            100,
            &["a", "b"],
            1000,
            vec![
                label("a", FactLabel::Relevant),
                label("b", FactLabel::Relevant),
            ],
        ),
        checkpoint(
            200,
            &["a"],
            1000,
            vec![
                label("a", FactLabel::Relevant),
                label("b", FactLabel::Retired),
            ],
        ),
    ];
    let evals = evaluate_checkpoints(&retired, 5).expect("valid input");
    assert_eq!(evals[1].still_relevant_facts, 1);
    assert_eq!(evals[1].forgotten_facts, 0);
    assert_eq!(evals[1].forgetting_rate, Some(0.0));

    let relevant = vec![
        checkpoint(
            100,
            &["a", "b"],
            1000,
            vec![
                label("a", FactLabel::Relevant),
                label("b", FactLabel::Relevant),
            ],
        ),
        checkpoint(
            200,
            &["a"],
            1000,
            vec![
                label("a", FactLabel::Relevant),
                label("b", FactLabel::Relevant),
            ],
        ),
    ];
    let evals = evaluate_checkpoints(&relevant, 5).expect("valid input");
    assert_eq!(evals[1].still_relevant_facts, 2);
    assert_eq!(evals[1].forgotten_facts, 1);
    assert_eq!(evals[1].forgetting_rate, Some(0.5));
}

#[test]
fn changing_labels_move_the_recall_denominator() {
    let checkpoints = vec![
        checkpoint(
            100,
            &["a"],
            1000,
            vec![
                label("a", FactLabel::Relevant),
                label("b", FactLabel::Relevant),
                label("c", FactLabel::Relevant),
            ],
        ),
        checkpoint(
            200,
            &["a"],
            1000,
            vec![
                label("a", FactLabel::Relevant),
                label("b", FactLabel::Irrelevant),
                label("c", FactLabel::Retired),
            ],
        ),
    ];
    let evals = evaluate_checkpoints(&checkpoints, 5).expect("valid input");
    assert_eq!(evals[0].relevant_total, 3);
    assert_eq!(ratio(&evals, 0), Some(1.0 / 3.0));
    assert_eq!(evals[1].relevant_total, 1);
    assert_eq!(ratio(&evals, 1), Some(1.0));
}

#[test]
fn zero_denominators_return_none() {
    // No relevant fact labelled -> recall None; zero tokens -> density None;
    // no hits returned -> contradiction rate None.
    let checkpoints = vec![checkpoint(
        100,
        &[],
        0,
        vec![label("a", FactLabel::Irrelevant)],
    )];
    let evals = evaluate_checkpoints(&checkpoints, 5).expect("valid input");
    assert_eq!(evals[0].relevant_total, 0);
    assert_eq!(ratio(&evals, 0), None);
    assert_eq!(evals[0].contradiction_rate, None);
    assert_eq!(evals[0].relevant_per_1k_tokens, None);
    assert_eq!(evals[0].forgetting_rate, None);
}

#[test]
fn no_evidence_checkpoint_reports_zero_counts() {
    // Relevant facts exist but nothing was returned: recall 0 of the labelled
    // denominator, density 0 of the supplied tokens — no fabricated number.
    let checkpoints = vec![checkpoint(
        100,
        &[],
        800,
        vec![
            label("a", FactLabel::Relevant),
            label("b", FactLabel::Relevant),
        ],
    )];
    let evals = evaluate_checkpoints(&checkpoints, 5).expect("valid input");
    assert_eq!(evals[0].distinct_hits_at_k, 0);
    assert_eq!(evals[0].relevant_at_k, 0);
    assert_eq!(evals[0].contradictory_at_k, 0);
    assert_eq!(evals[0].relevant_total, 2);
    assert_eq!(ratio(&evals, 0), Some(0.0));
    assert_eq!(evals[0].contradiction_rate, None);
    assert_eq!(evals[0].relevant_per_1k_tokens, Some(0.0));
}

#[test]
fn unlabelled_hits_are_never_inferred() {
    // y was returned but carries no label at this reference time: it counts as
    // a returned hit, never as relevant or contradictory.
    let checkpoints = vec![checkpoint(
        100,
        &["x", "y"],
        1000,
        vec![label("x", FactLabel::Relevant)],
    )];
    let evals = evaluate_checkpoints(&checkpoints, 5).expect("valid input");
    assert_eq!(evals[0].distinct_hits_at_k, 2);
    assert_eq!(evals[0].relevant_at_k, 1);
    assert_eq!(evals[0].contradictory_at_k, 0);
    assert_eq!(evals[0].relevant_total, 1);
    assert_eq!(ratio(&evals, 0), Some(1.0));
    // An unlabelled previously recovered fact is unknown, not forgotten.
    let checkpoints = vec![
        checkpoint(
            100,
            &["x", "y"],
            1000,
            vec![
                label("x", FactLabel::Relevant),
                label("y", FactLabel::Relevant),
            ],
        ),
        checkpoint(200, &["x"], 1000, vec![label("x", FactLabel::Relevant)]),
    ];
    let evals = evaluate_checkpoints(&checkpoints, 5).expect("valid input");
    assert_eq!(evals[1].still_relevant_facts, 1);
    assert_eq!(evals[1].forgotten_facts, 0);
    assert_eq!(evals[1].forgetting_rate, Some(0.0));
}

#[test]
fn k_beyond_the_ranked_list_uses_all_positions() {
    let checkpoints = vec![checkpoint(
        100,
        &["a", "b"],
        1000,
        vec![
            label("a", FactLabel::Relevant),
            label("b", FactLabel::Irrelevant),
        ],
    )];
    let evals = evaluate_checkpoints(&checkpoints, 99).expect("valid input");
    assert_eq!(evals[0].distinct_hits_at_k, 2);
    assert_eq!(evals[0].relevant_at_k, 1);
    assert_eq!(ratio(&evals, 0), Some(1.0));
}

#[test]
fn empty_checkpoint_list_is_an_empty_result() {
    let evals = evaluate_checkpoints(&[], 5).expect("valid input");
    assert!(evals.is_empty());
}

#[test]
fn rejects_k_zero() {
    let checkpoints = vec![checkpoint(100, &["a"], 1000, vec![])];
    let err = evaluate_checkpoints(&checkpoints, 0).expect_err("k = 0 must be rejected");
    assert!(matches!(err, RetrievalError::InvalidRequest(_)), "{err}");
}

#[test]
fn rejects_duplicate_or_out_of_order_instants() {
    let duplicate = vec![
        checkpoint(100, &["a"], 1000, vec![]),
        checkpoint(100, &["a"], 1000, vec![]),
    ];
    assert!(matches!(
        evaluate_checkpoints(&duplicate, 5),
        Err(RetrievalError::InvalidRequest(_))
    ));
    let descending = vec![
        checkpoint(200, &["a"], 1000, vec![]),
        checkpoint(100, &["a"], 1000, vec![]),
    ];
    assert!(matches!(
        evaluate_checkpoints(&descending, 5),
        Err(RetrievalError::InvalidRequest(_))
    ));
}

#[test]
fn rejects_ambiguous_duplicate_labels() {
    // The same fact labelled twice in one checkpoint is ambiguous.
    let checkpoints = vec![checkpoint(
        100,
        &["a"],
        1000,
        vec![
            label("a", FactLabel::Relevant),
            label("a", FactLabel::Irrelevant),
        ],
    )];
    assert!(matches!(
        evaluate_checkpoints(&checkpoints, 5),
        Err(RetrievalError::InvalidRequest(_))
    ));
}

#[test]
fn rejects_bad_identifiers() {
    // Blank, control-character and oversized identifiers are rejected at the
    // evaluation boundary (ADR-011 rules via `MemoryId::new`).
    for bad in ["", "   ", "bad\nid", &"x".repeat(257)] {
        let checkpoints = vec![checkpoint(100, &[bad], 1000, vec![])];
        let err =
            evaluate_checkpoints(&checkpoints, 5).expect_err("bad identifier must be rejected");
        assert!(
            matches!(err, RetrievalError::InvalidRequest(_)),
            "{bad:?}: {err}"
        );

        let checkpoints = vec![checkpoint(
            100,
            &["a"],
            1000,
            vec![label(bad, FactLabel::Relevant)],
        )];
        let err = evaluate_checkpoints(&checkpoints, 5)
            .expect_err("bad label identifier must be rejected");
        assert!(
            matches!(err, RetrievalError::InvalidRequest(_)),
            "{bad:?}: {err}"
        );
    }
}
