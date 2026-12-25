//! Measured loopback parity of the `LocalInProcess` tier against the live
//! local proxy (`http://127.0.0.1:8082/v1`, omlx): embedding and rerank on a
//! fixed small corpus, plus p50/p95 latency and quality against the
//! deterministic floor (FASE 6, S1 benchmark, T1).
//!
//! Ignored by default: it needs the local proxy running on this host. Run it
//! explicitly and read the printed numbers:
//!
//! ```text
//! cargo test -p rhizoma-ai --features local-inference \
//!     --test local_inference_live -- --ignored --nocapture --test-threads=1
//! ```

#![cfg(feature = "local-inference")]

use std::time::{Duration, Instant};

use rhizoma_ai::local_inference::{
    DEFAULT_LOCAL_EMBED_MODEL, DEFAULT_LOCAL_RERANK_MODEL, LOCAL_MODEL_SOURCE,
    LocalInferenceConfig, TierResolution, resolve_tier,
};
use rhizoma_ai::{
    ConsentRecord, ConsentRegistry, DEFAULT_LOOPBACK_BASE_URL, EmbedRequest, Embedder,
    LocalHashEmbedder, LoopbackProvider, MODEL_DIGEST_EMBED_CPU, MODEL_DIGEST_RERANK_CPU,
    ProviderConfig, RerankRequest, Reranker,
};

/// The fixed small corpus: eight documents, three of them relevant to one of
/// the three queries.
const CORPUS: [&str; 8] = [
    "The loopback inference endpoint listens on port 8082 and needs no API key.",
    "A paella is cooked with rice, saffron, and a wide shallow pan.",
    "Embedding vectors from the small model carry 1024 dimensions.",
    "The reranker reorders the candidate documents and improves precision.",
    "Consent records carry a digest, a source, and the grant timestamp.",
    "The tide table for the harbour is published every January.",
    "Mountaineers acclimatise above three thousand metres before a summit push.",
    "A sourdough starter is fed with flour and water every day.",
];

/// `(query, index of the relevant document in CORPUS)`. The queries are
/// deliberately paraphrased so that no query token appears verbatim in its
/// relevant document: the corpus measures semantic retrieval, not lexical
/// overlap (which is what the deterministic floor carries).
const QUERIES: [(&str, usize); 3] = [
    (
        "how do I point the client at a local server without credentials",
        0,
    ),
    ("how many numbers describe each passage", 2),
    ("does reordering candidates make the results better", 3),
];

const ITERATIONS: usize = 20;

fn granted_registry() -> ConsentRegistry {
    let mut registry = ConsentRegistry::new();
    registry.grant(ConsentRecord::new(
        DEFAULT_LOCAL_EMBED_MODEL,
        MODEL_DIGEST_EMBED_CPU,
        LOCAL_MODEL_SOURCE,
        1_796_000_000,
    ));
    registry.grant(ConsentRecord::new(
        DEFAULT_LOCAL_RERANK_MODEL,
        MODEL_DIGEST_RERANK_CPU,
        LOCAL_MODEL_SOURCE,
        1_796_000_000,
    ));
    registry
}

/// The plain loopback HTTP tier pointed at the same proxy with the same CPU-first
/// models: the parity reference.
fn loopback_reference(base_url: String) -> LoopbackProvider {
    let mut config = ProviderConfig::default_local();
    config.embed_base_url = base_url.clone();
    config.rerank_base_url = base_url;
    config.embed_model = DEFAULT_LOCAL_EMBED_MODEL.to_string();
    config.rerank_model = DEFAULT_LOCAL_RERANK_MODEL.to_string();
    LoopbackProvider::from_config(config).expect("the reference config is valid")
}

fn percentile(samples: &mut [Duration], fraction: f64) -> Duration {
    samples.sort_unstable();
    let rank = ((samples.len() as f64) * fraction).ceil() as usize;
    samples[rank.clamp(1, samples.len()) - 1]
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

/// Top-1 relevant-document accuracy and mean reciprocal rank over one ranking
/// per query, each ranking a list of corpus indices, best first.
fn accuracy_and_mrr(rankings: &[Vec<usize>]) -> (f64, f64) {
    let mut hits = 0usize;
    let mut reciprocal = 0.0f64;
    for (ranking, (_query, expected)) in rankings.iter().zip(QUERIES) {
        let position = ranking
            .iter()
            .position(|index| *index == expected)
            .expect("the relevant document is in the corpus");
        if position == 0 {
            hits += 1;
        }
        reciprocal += 1.0 / (position as f64 + 1.0);
    }
    let total = QUERIES.len() as f64;
    (hits as f64 / total, reciprocal / total)
}

/// One ranking of CORPUS per query, by cosine similarity against the query
/// embedding.
fn cosine_ranking(embedder: &dyn Embedder) -> Vec<Vec<usize>> {
    let documents: Vec<String> = CORPUS.iter().map(|doc| (*doc).to_string()).collect();
    let document_vectors = embedder
        .embed(&EmbedRequest::documents(&documents))
        .expect("the corpus embeds");
    let mut per_query: Vec<Vec<usize>> = Vec::new();
    for (query, _) in QUERIES {
        let query_vector = embedder
            .embed(&EmbedRequest::query(query))
            .expect("the query embeds")
            .remove(0);
        let mut scored: Vec<(usize, f64)> = document_vectors
            .iter()
            .enumerate()
            .map(|(index, document)| {
                (
                    index,
                    query_vector
                        .cosine_similarity(document)
                        .unwrap_or(f64::NEG_INFINITY),
                )
            })
            .collect();
        scored.sort_by(|left, right| {
            right
                .1
                .partial_cmp(&left.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(left.0.cmp(&right.0))
        });
        per_query.push(scored.iter().map(|(index, _)| *index).collect());
    }
    per_query
}

#[test]
#[ignore = "requires the local proxy at http://127.0.0.1:8082/v1"]
fn measured_parity_of_the_local_tier_against_the_loopback_proxy() {
    let base_url = DEFAULT_LOOPBACK_BASE_URL.to_string();
    let config = LocalInferenceConfig::default_local();
    let local = match resolve_tier(config, granted_registry()) {
        TierResolution::Local(provider) => provider,
        TierResolution::Deterministic(degradation) => {
            panic!("the local tier must resolve against the live proxy: {degradation:?}")
        }
    };
    let reference = loopback_reference(base_url.clone());

    let documents: Vec<String> = CORPUS.iter().map(|doc| (*doc).to_string()).collect();
    let local_vectors = local
        .embed(&EmbedRequest::documents(&documents))
        .expect("the local tier embeds the corpus");
    let reference_vectors = reference
        .embed(&EmbedRequest::documents(&documents))
        .expect("the loopback tier embeds the corpus");
    assert_eq!(local_vectors.len(), reference_vectors.len());
    for (index, (local_vector, reference_vector)) in
        local_vectors.iter().zip(&reference_vectors).enumerate()
    {
        assert_eq!(
            local_vector.values(),
            reference_vector.values(),
            "document {index} must carry the same vector on both tiers"
        );
    }
    println!(
        "PARITY embedding: {} vectors, dim {}, 0 differing components (local tier == loopback \
         http tier, same proxy and same model)",
        local_vectors.len(),
        local_vectors[0].dim()
    );

    for (query, _) in QUERIES {
        let local_scores = local
            .rerank(&RerankRequest::new(query, documents.clone()))
            .expect("the local tier reranks");
        let reference_scores = reference
            .rerank(&RerankRequest::new(query, documents.clone()))
            .expect("the loopback tier reranks");
        assert_eq!(local_scores.len(), reference_scores.len());
        for (local_score, reference_score) in local_scores.iter().zip(&reference_scores) {
            assert_eq!(local_score.index, reference_score.index);
            assert!(
                (local_score.score - reference_score.score).abs() < 1e-9,
                "score mismatch on `{query}`: {} vs {}",
                local_score.score,
                reference_score.score
            );
        }
    }
    println!(
        "PARITY rerank: {} queries x {} documents, 0 differing scores above 1e-9",
        QUERIES.len(),
        documents.len()
    );

    // Quality: local tier vs the deterministic floor, on the fixed corpus.
    for (label, embedder, reranker) in [
        (
            "local_tier",
            local.as_ref() as &dyn Embedder,
            local.as_ref() as &dyn Reranker,
        ),
        (
            "deterministic_floor",
            &LocalHashEmbedder::new() as &dyn Embedder,
            &rhizoma_ai::PassthroughReranker as &dyn Reranker,
        ),
    ] {
        let (accuracy, mrr) = accuracy_and_mrr(&cosine_ranking(embedder));
        println!("QUALITY {label} embed_top1={accuracy:.3} embed_mrr={mrr:.3}");
        let mut reranked: Vec<Vec<usize>> = Vec::new();
        for (query, _) in QUERIES {
            let mut scores = reranker
                .rerank(&RerankRequest::new(query, documents.clone()))
                .expect("the tier reranks");
            scores.sort_by(|left, right| {
                right
                    .score
                    .partial_cmp(&left.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(left.index.cmp(&right.index))
            });
            reranked.push(scores.iter().map(|score| score.index).collect());
        }
        let (accuracy, mrr) = accuracy_and_mrr(&reranked);
        println!("QUALITY {label} rerank_top1={accuracy:.3} rerank_mrr={mrr:.3}");
    }

    // Latency: warm-up call, then ITERATIONS measured calls per capability.
    let _ = local
        .embed(&EmbedRequest::documents(&documents))
        .expect("warm-up embed");
    let _ = local
        .rerank(&RerankRequest::new(QUERIES[0].0, documents.clone()))
        .expect("warm-up rerank");

    let mut embed_samples = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        let started = Instant::now();
        let _ = local
            .embed(&EmbedRequest::documents(&documents))
            .expect("measured embed");
        embed_samples.push(started.elapsed());
    }
    let mut rerank_samples = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        let started = Instant::now();
        let _ = local
            .rerank(&RerankRequest::new(QUERIES[0].0, documents.clone()))
            .expect("measured rerank");
        rerank_samples.push(started.elapsed());
    }
    println!(
        "LATENCY embed batch={} n={} p50={:.1}ms p95={:.1}ms max={:.1}ms",
        documents.len(),
        ITERATIONS,
        millis(percentile(&mut embed_samples, 0.50)),
        millis(percentile(&mut embed_samples, 0.95)),
        millis(*embed_samples.iter().max().expect("samples")),
    );
    println!(
        "LATENCY rerank docs={} n={} p50={:.1}ms p95={:.1}ms max={:.1}ms",
        documents.len(),
        ITERATIONS,
        millis(percentile(&mut rerank_samples, 0.50)),
        millis(percentile(&mut rerank_samples, 0.95)),
        millis(*rerank_samples.iter().max().expect("samples")),
    );
}
