//! Property tests for the total-order ranking and the `top_k` prefix invariant
//! (ADR-008: `hybrid_score` is the only ordering key, selection is a prefix of
//! the exhaustive ranking).
//!
//! Both invariants are checked through the public interface only: generated
//! candidate pools (repeated vocabulary so score ties are common), a generated
//! input permutation, and the returned [`SearchResult`] of the keyword-only
//! floor (no provider, so the plan is deterministic for every input).

mod common;

use proptest::prelude::*;
use rhizoma_domain::MemoryKind;
use rhizoma_retrieval::{
    Candidate, Capabilities, Retriever, RuleId, RulePlanSelector, SearchRequest,
};

use common::{SteppingClock, candidate, ts};

/// The query used by both properties: two useful terms, no cue, no identifier.
const QUERY: &str = "cache servidor";

/// Builds one retrieval over `pool` with the keyword floor (no provider).
fn search(pool: Vec<Candidate>, top_k: usize) -> rhizoma_retrieval::SearchResult {
    let records = rhizoma_retrieval::RecordSet::new(pool);
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    retriever.search(&SearchRequest::new(QUERY).with_top_k(top_k))
}

/// `(id, hybrid_score, instant_millis)` of every returned row, in ranked order.
fn ranked(result: &rhizoma_retrieval::SearchResult) -> Vec<(String, f64)> {
    result
        .results
        .iter()
        .map(|hit| (hit.id.to_string(), hit.hybrid_score))
        .collect()
}

/// A generated candidate: identifier, content and record-time instant.
#[derive(Debug, Clone)]
struct CandidateSpec {
    index: usize,
    terms: Vec<usize>,
    updated_at: i64,
}

fn candidate_strategy() -> impl Strategy<Value = CandidateSpec> {
    (
        0usize..7,
        prop::collection::vec(0usize..3, 1..4),
        prop_oneof![Just(1_000_i64), Just(1_500_i64), Just(2_000_i64)],
    )
        .prop_map(|(index, terms, updated_at)| CandidateSpec {
            index,
            terms,
            updated_at,
        })
}

/// A generated pool with distinct identifiers (record ids are unique by
/// contract), keeping the first specification of each identifier.
fn pool_strategy() -> impl Strategy<Value = Vec<CandidateSpec>> {
    prop::collection::vec(candidate_strategy(), 1..6).prop_map(|specs| {
        let mut seen: Vec<usize> = Vec::new();
        specs
            .into_iter()
            .filter(|spec| {
                if seen.contains(&spec.index) {
                    false
                } else {
                    seen.push(spec.index);
                    true
                }
            })
            .collect()
    })
}

fn build_pool(specs: &[CandidateSpec]) -> Vec<Candidate> {
    let vocabulary = ["cache", "servidor", "grafo"];
    specs
        .iter()
        .map(|spec| {
            let content: Vec<&str> = spec
                .terms
                .iter()
                .map(|slot| vocabulary[*slot % vocabulary.len()])
                .collect();
            candidate(
                &format!("r{}", spec.index),
                &content.join(" "),
                MemoryKind::Semantic,
            )
            .with_instants(ts(spec.updated_at), ts(spec.updated_at))
        })
        .collect()
}

/// Applies `keys` to `pool` as an input permutation (stable sort by key), so the
/// same generated pool can be fed to the engine in any arrival order.
fn permute(pool: &[Candidate], keys: &[u64]) -> Vec<Candidate> {
    let mut order: Vec<usize> = (0..pool.len()).collect();
    order.sort_by_key(|index| (keys[*index], *index));
    order.into_iter().map(|index| pool[index].clone()).collect()
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 96,
        max_shrink_iters: 2_000,
        .. ProptestConfig::default()
    })]

    /// The ranking is a total order independent of the arrival order of the
    /// pool, and equal scores order by recency descending then id ascending.
    #[test]
    fn the_ranking_is_a_total_order_independent_of_input_permutation(
        specs in pool_strategy(),
        keys in prop::collection::vec(any::<u64>(), 6),
    ) {
        let pool = build_pool(&specs);
        let first = search(pool.clone(), 10);
        prop_assert_eq!(first.plan_trace.rule_id, RuleId::R0);
        prop_assert_eq!(first.explanations.len(), first.results.len());
        for hit in &first.results {
            prop_assert!(hit.hybrid_score.is_finite());
            // The keyword floor: hybrid_score is the keyword score, no boost.
            prop_assert!((hit.hybrid_score - hit.keyword_score).abs() < 1e-12);
        }
        prop_assert!(
            first
                .results
                .windows(2)
                .all(|pair| pair[0].hybrid_score >= pair[1].hybrid_score),
            "hybrid_score is non-increasing"
        );
        // Tie-breaking: equal scores order by recency descending, then id.
        for pair in first.results.windows(2) {
            if (pair[0].hybrid_score - pair[1].hybrid_score).abs() < 1e-12 {
                let left = pool
                    .iter()
                    .find(|record| record.id == pair[0].id)
                    .expect("ranked row belongs to the pool");
                let right = pool
                    .iter()
                    .find(|record| record.id == pair[1].id)
                    .expect("ranked row belongs to the pool");
                let left_instant = left.latest_instant().expect("generated instant").millis();
                let right_instant = right.latest_instant().expect("generated instant").millis();
                prop_assert!(
                    left_instant > right_instant
                        || (left_instant == right_instant && pair[0].id < pair[1].id),
                    "tie between {} and {} follows recency then id",
                    pair[0].id,
                    pair[1].id
                );
            }
        }

        // Every arrival order of the same pool yields the same ranking.
        let permuted = search(permute(&pool, &keys), 10);
        prop_assert_eq!(ranked(&permuted), ranked(&first));

        // The explanation trace stays aligned with the returned rows.
        for (hit, explanation) in permuted.results.iter().zip(&permuted.explanations) {
            prop_assert_eq!(explanation.id.as_str(), hit.id.as_str());
            prop_assert!((explanation.hybrid - hit.hybrid_score).abs() < 1e-12);
        }
    }

    /// A larger `top_k` only extends the ranking: `results(k)` is a prefix of
    /// `results(k + 1)` and never holds more than `top_k` rows.
    #[test]
    fn every_result_set_is_a_prefix_of_the_next_top_k(
        specs in pool_strategy(),
        top_k in 1usize..8,
    ) {
        let pool = build_pool(&specs);
        let smaller = search(pool.clone(), top_k);
        let larger = search(pool, top_k + 1);
        prop_assert!(smaller.results.len() <= top_k);
        prop_assert!(larger.results.len() <= top_k + 1);
        prop_assert!(smaller.results.len() <= larger.results.len());

        let smaller_ids = ranked(&smaller);
        let larger_ids = ranked(&larger);
        prop_assert_eq!(
            &larger_ids[..smaller_ids.len()],
            &smaller_ids[..],
            "results(top_k) is a prefix of results(top_k + 1)"
        );
    }
}
