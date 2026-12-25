//! The deterministic tier: the hashing embedder for keyword-only and test use,
//! the passthrough reranker, the extractive completer floor and the rule-based
//! entity extractor. None of them claims to be a model; every assertion here is
//! a mechanical property (determinism, shape, ordering), never a quality claim.

use rhizoma_ai::{
    Completer, CompletionRequest, EmbedRequest, EmbedRole, Embedder, EntityExtractor,
    ExtractionRequest, ExtractiveCompleter, LOCAL_HASH_EMBEDDING_DIM, LocalHashEmbedder,
    PassthroughReranker, ProviderKind, RerankRequest, Reranker, RuleEntityExtractor,
};

fn cosine(left: &rhizoma_ai::Embedding, right: &rhizoma_ai::Embedding) -> f64 {
    left.cosine_similarity(right)
        .expect("two non-zero vectors of the same dimension have a cosine")
}

#[test]
fn the_hash_embedder_is_deterministic_across_calls_and_instances() {
    let first = LocalHashEmbedder::new();
    let second = LocalHashEmbedder::new();
    let text = "el servidor reinicia la cache del servidor".to_string();

    let single = std::slice::from_ref(&text);
    let from_first = first
        .embed(&EmbedRequest::documents(single))
        .expect("the offline embedder never fails");
    let from_first_again = first
        .embed(&EmbedRequest::documents(single))
        .expect("the offline embedder never fails");
    let from_second = second
        .embed(&EmbedRequest::documents(single))
        .expect("the offline embedder never fails");

    assert_eq!(from_first, from_first_again);
    assert_eq!(from_first, from_second);
    assert_eq!(from_first.len(), 1);
    assert_eq!(from_first[0].dim(), LOCAL_HASH_EMBEDDING_DIM);
    assert_eq!(first.dim(), LOCAL_HASH_EMBEDDING_DIM);
}

#[test]
fn the_hash_embedder_reports_itself_as_a_deterministic_floor_not_a_model() {
    let embedder = LocalHashEmbedder::new();
    assert_eq!(embedder.kind(), ProviderKind::Deterministic);
    assert_eq!(embedder.name(), "local-hash-offline");
    assert!(embedder.is_available());
    assert_eq!(embedder.fingerprint(), "local-hash-offline:v1:dim=256");
}

#[test]
fn the_hash_embedder_returns_unit_vectors_that_separate_unrelated_texts() {
    let embedder = LocalHashEmbedder::new();
    let embeddings = embedder
        .embed(&EmbedRequest::documents(&[
            "servidor reinicia la cache".to_string(),
            "el servidor reinicia la cache del servidor".to_string(),
            "banana zebra cuantica".to_string(),
        ]))
        .expect("the offline embedder never fails");

    assert_eq!(embeddings.len(), 3, "batch order and length are preserved");
    for embedding in &embeddings {
        let norm = embedding.l2_norm();
        assert!(
            (norm - 1.0).abs() < 1e-6,
            "a non-empty text yields a unit vector, got norm {norm}"
        );
    }
    assert_ne!(embeddings[0], embeddings[2]);
    let related = cosine(&embeddings[0], &embeddings[1]);
    let unrelated = cosine(&embeddings[0], &embeddings[2]);
    assert!(
        related > unrelated,
        "a shared-token text must be closer than a disjoint one: {related} vs {unrelated}"
    );
    assert!((cosine(&embeddings[0], &embeddings[0]) - 1.0).abs() < 1e-6);
}

#[test]
fn the_hash_embedder_returns_a_zero_vector_for_empty_text() {
    let embedder = LocalHashEmbedder::new();
    let embeddings = embedder
        .embed(&EmbedRequest::documents(&[
            String::new(),
            "   \t\n ".to_string(),
        ]))
        .expect("empty text is a value, not an error");
    for embedding in &embeddings {
        assert_eq!(embedding.dim(), LOCAL_HASH_EMBEDDING_DIM);
        assert!(embedding.is_zero(), "empty text carries no signal");
    }
    assert_eq!(embeddings[0].cosine_similarity(&embeddings[0]), None);
}

#[test]
fn the_hash_embedder_ignores_the_role_and_survives_unicode() {
    let embedder = LocalHashEmbedder::new();
    let document = embedder
        .embed(&EmbedRequest::new(
            &["memoria episódica ✓".to_string()],
            EmbedRole::Document,
        ))
        .expect("unicode text embeds");
    let query = embedder
        .embed(&EmbedRequest::new(
            &["memoria episódica ✓".to_string()],
            EmbedRole::Query,
        ))
        .expect("unicode text embeds");
    assert_eq!(document, query);
    assert!((document[0].l2_norm() - 1.0).abs() < 1e-6);
}

#[test]
fn the_hash_embedder_refuses_a_zero_dimension() {
    let error = LocalHashEmbedder::with_dim(0).expect_err("a zero dimension is refused loudly");
    assert_eq!(
        error.to_string(),
        "dim must be a positive dimension, got '0'"
    );
    let embedder = LocalHashEmbedder::with_dim(16).expect("a positive dimension is accepted");
    assert_eq!(embedder.dim(), 16);
    let embedding = embedder
        .embed(&EmbedRequest::documents(&["hola".to_string()]))
        .expect("embeds");
    assert_eq!(embedding[0].dim(), 16);
}

#[test]
fn an_empty_batch_never_reaches_a_provider_and_yields_nothing() {
    let embedder = LocalHashEmbedder::new();
    assert!(
        embedder
            .embed(&EmbedRequest::documents(&[]))
            .expect("empty batch is a value")
            .is_empty()
    );
    let reranker = PassthroughReranker;
    assert!(
        reranker
            .rerank(&RerankRequest::new("q", Vec::new()))
            .expect("empty documents is a value")
            .is_empty()
    );
}

#[test]
fn the_passthrough_reranker_keeps_the_declaration_order_without_a_relevance_claim() {
    let reranker = PassthroughReranker;
    assert_eq!(reranker.kind(), ProviderKind::Deterministic);
    assert_eq!(reranker.name(), "passthrough");
    assert!(reranker.is_available());

    let scores = reranker
        .rerank(&RerankRequest::new(
            "servidor",
            vec!["uno".to_string(), "dos".to_string(), "tres".to_string()],
        ))
        .expect("the passthrough reranker never fails");
    assert_eq!(scores.len(), 3);
    for (position, score) in scores.iter().enumerate() {
        assert_eq!(score.index, position);
        assert!((score.score - 1.0).abs() < f64::EPSILON);
    }
}

#[test]
fn the_extractive_completer_stops_at_a_sentence_boundary_within_the_budget() {
    let completer = ExtractiveCompleter::new();
    assert_eq!(completer.kind(), ProviderKind::Deterministic);
    assert_eq!(completer.name(), "extractive-floor");
    assert!(completer.is_available());

    let prompt = "First sentence here. Second sentence here.".to_string();
    let completion = completer
        .complete(&CompletionRequest::new(prompt.clone()).with_max_tokens(5))
        .expect("the extractive floor never fails");
    assert_eq!(completion.text, "First sentence here.");
    assert_eq!(completion.finish_reason, "stop");
    assert!(prompt.starts_with(&completion.text));

    let again = completer
        .complete(&CompletionRequest::new(prompt.clone()).with_max_tokens(5))
        .expect("deterministic");
    assert_eq!(completion, again);

    let whole = completer
        .complete(&CompletionRequest::new(prompt.clone()))
        .expect("the default budget holds this prompt whole");
    assert_eq!(whole.text, prompt);
    assert_eq!(whole.finish_reason, "stop");
}

#[test]
fn the_extractive_completer_marks_a_mid_sentence_cut_as_length() {
    let completer = ExtractiveCompleter::new();
    let completion = completer
        .complete(
            &CompletionRequest::new("no terminator in this long text".to_string())
                .with_max_tokens(2),
        )
        .expect("the extractive floor never fails");
    assert_eq!(completion.text, "no termi");
    assert_eq!(completion.finish_reason, "length");

    let empty = completer
        .complete(&CompletionRequest::new(String::new()))
        .expect("empty prompt");
    assert_eq!(empty.text, "");
    assert_eq!(empty.finish_reason, "stop");

    let zero_budget = completer
        .complete(&CompletionRequest::new("texto".to_string()).with_max_tokens(0))
        .expect("zero budget is a value");
    assert_eq!(zero_budget.text, "");
    assert_eq!(zero_budget.finish_reason, "length");
}

#[test]
fn the_rule_entity_extractor_finds_quoted_spans_and_capitalised_names() {
    let extractor = RuleEntityExtractor;
    assert_eq!(extractor.kind(), ProviderKind::Deterministic);
    assert_eq!(extractor.name(), "rule-entity");
    assert!(extractor.is_available());

    let text = "The \"Rhizoma Memory\" engine was used by Ana in Madrid. Then today we ship.";
    let entities = extractor
        .extract(&ExtractionRequest::new(text))
        .expect("the rule extractor never fails");
    let pairs: Vec<(&str, &str, f64)> = entities
        .iter()
        .map(|entity| (entity.key.as_str(), entity.label.as_str(), entity.score))
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("rhizoma memory", "Rhizoma Memory", 1.0),
            ("ana", "Ana", 0.5),
            ("madrid", "Madrid", 0.5),
        ]
    );

    let repeated = extractor
        .extract(&ExtractionRequest::new("hoy Ana talks to Ana about Madrid"))
        .expect("the rule extractor never fails");
    assert_eq!(
        repeated
            .iter()
            .map(|entity| entity.key.as_str())
            .collect::<Vec<_>>(),
        vec!["ana", "madrid"],
        "a repeated entity is emitted once, in first-seen order"
    );

    assert!(
        extractor
            .extract(&ExtractionRequest::new("   "))
            .expect("blank text is a value")
            .is_empty()
    );
}
