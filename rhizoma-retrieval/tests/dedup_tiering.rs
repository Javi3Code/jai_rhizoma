//! Dedup and tiering parity with the audited `src/rhizoma/core/dedup.py` and
//! `src/rhizoma/core/tiering.py` examples.

use rhizoma_domain::MemoryId;
use rhizoma_retrieval::{
    DEFAULT_DEDUP_THRESHOLD, DEFAULT_SHINGLE_SIZE, DedupCandidate, DedupConfig, RetrievalError,
    Tier, find_duplicates, jaccard, keep_indices, normalize_tokens, shingles, tiers,
};

fn id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid memory id")
}

fn dedup_candidate(raw_id: &str, content: &str, hybrid_score: f64) -> DedupCandidate {
    DedupCandidate {
        id: id(raw_id),
        content: content.to_string(),
        hybrid_score,
    }
}

#[test]
fn tokenization_and_shingles_match_the_audited_examples() {
    // Audited normalize_tokens('Configuración del servidor: reinicia la caché!')
    assert_eq!(
        normalize_tokens("Configuración del servidor: reinicia la caché!"),
        vec![
            "configuracion",
            "del",
            "servidor",
            "reinicia",
            "la",
            "cache"
        ]
    );
    // Audited sorted(shingles(normalize_tokens('el servidor reinicia la cache')))
    let tokens = normalize_tokens("el servidor reinicia la cache");
    assert_eq!(
        shingles(&tokens, DEFAULT_SHINGLE_SIZE).expect("valid size"),
        vec![
            "el servidor reinicia",
            "reinicia la cache",
            "servidor reinicia la",
        ]
    );
    // A token list shorter than the window falls back to its own tokens.
    let short = normalize_tokens("cache");
    assert_eq!(shingles(&short, 3).expect("valid size"), vec!["cache"]);
    assert!(matches!(
        shingles(&tokens, 0),
        Err(RetrievalError::InvalidShingleSize { value: 0 })
    ));
    // The same words in a different order are not a shared sentence.
    let left = shingles(&normalize_tokens("el servidor reinicia la cache"), 3).expect("valid");
    let right = shingles(&normalize_tokens("la cache reinicia el servidor"), 3).expect("valid");
    assert_eq!(jaccard(&left, &right), 0.0);
    // No evidence is not duplication.
    assert_eq!(jaccard(&[], &[]), 0.0);
}

#[test]
fn dedup_matches_the_audited_group_and_keep_indices() {
    let candidates = vec![
        dedup_candidate("1", "el servidor reinicia la cache automaticamente", 0.9),
        dedup_candidate("2", "el servidor reinicia la cache automaticamente", 0.5),
        dedup_candidate("3", "otra memoria distinta sobre grafos", 0.4),
    ];
    let config = DedupConfig::default();
    assert_eq!(config.threshold, DEFAULT_DEDUP_THRESHOLD);
    assert_eq!(config.shingle_size, DEFAULT_SHINGLE_SIZE);

    let groups = find_duplicates(&candidates, &config).expect("valid config");
    assert_eq!(groups.len(), 1);
    let group = &groups[0];
    assert_eq!(group.winner_index, 0);
    assert_eq!(group.winner_id, id("1"));
    assert_eq!(group.suppressed_indices, vec![1]);
    assert_eq!(group.suppressed_ids, vec![id("2")]);
    assert!((group.similarity - 1.0).abs() < 1e-12);

    assert_eq!(
        keep_indices(&candidates, &config).expect("valid config"),
        vec![0, 2]
    );
    assert!(keep_indices(&[], &config).expect("valid config").is_empty());
}

#[test]
fn dedup_ties_go_to_the_earlier_candidate_and_chains_collapse_once() {
    let tied = vec![
        dedup_candidate("a", "el servidor reinicia la cache", 0.5),
        dedup_candidate("b", "el servidor reinicia la cache", 0.5),
    ];
    let groups = find_duplicates(&tied, &DedupConfig::default()).expect("valid config");
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].winner_index, 0);
    assert_eq!(groups[0].suppressed_ids, vec![id("b")]);

    // A ~ B and B ~ C close one group even when A ~ C alone is below the cut
    // (audited example: ab = bc = 0.778, ac = 0.6, threshold 0.7).
    let chain = vec![
        dedup_candidate(
            "a",
            "alfa uno dos tres cuatro cinco seis siete ocho nueve",
            0.9,
        ),
        dedup_candidate(
            "b",
            "uno dos tres cuatro cinco seis siete ocho nueve diez",
            0.8,
        ),
        dedup_candidate(
            "c",
            "dos tres cuatro cinco seis siete ocho nueve diez once",
            0.7,
        ),
    ];
    let chain_config = DedupConfig::new(0.7, 3).expect("valid config");
    let groups = find_duplicates(&chain, &chain_config).expect("valid config");
    assert_eq!(groups.len(), 1, "the chain is one transitive group");
    assert_eq!(groups[0].winner_index, 0);
    assert_eq!(groups[0].suppressed_indices, vec![1, 2]);
    assert!((groups[0].similarity - 0.7777777777777778).abs() < 1e-12);
    assert_eq!(
        keep_indices(&chain, &chain_config).expect("valid config"),
        vec![0]
    );
}

#[test]
fn a_candidate_without_content_is_never_suppressed() {
    let candidates = vec![
        dedup_candidate("empty-1", "", 0.5),
        dedup_candidate("empty-2", "   ", 0.5),
        dedup_candidate("full", "el servidor reinicia la cache", 0.5),
    ];
    let kept = keep_indices(&candidates, &DedupConfig::default()).expect("valid config");
    assert_eq!(kept, vec![0, 1, 2]);
}

#[test]
fn an_out_of_range_threshold_is_rejected() {
    assert!(matches!(
        DedupConfig::new(0.0, 3),
        Err(RetrievalError::InvalidThreshold { value }) if value == 0.0
    ));
    assert!(matches!(
        DedupConfig::new(1.5, 3),
        Err(RetrievalError::InvalidThreshold { .. })
    ));
    assert!(matches!(
        DedupConfig::new(0.8, 0),
        Err(RetrievalError::InvalidShingleSize { value: 0 })
    ));
}

#[test]
fn tiering_matches_the_audited_examples() {
    let label = |tier: Tier| tier.as_str();

    assert_eq!(
        tiers(&[0.9, 0.5, 0.4, 0.3], 1)
            .iter()
            .map(|t| label(*t))
            .collect::<Vec<_>>(),
        vec!["smart", "weak", "weak", "weak"]
    );
    assert_eq!(
        tiers(&[0.5, 0.5, 0.5], 1)
            .iter()
            .map(|t| label(*t))
            .collect::<Vec<_>>(),
        vec!["weak", "weak", "weak"]
    );
    assert_eq!(
        tiers(&[0.2, 0.1], 1)
            .iter()
            .map(|t| label(*t))
            .collect::<Vec<_>>(),
        vec!["smart", "weak"]
    );
    assert_eq!(
        tiers(&[1.0], 1)
            .iter()
            .map(|t| label(*t))
            .collect::<Vec<_>>(),
        vec!["weak"]
    );
    assert!(tiers(&[], 1).is_empty());
    assert_eq!(
        tiers(&[0.95, 0.9, 0.9, 0.2, 0.1], 1)
            .iter()
            .map(|t| label(*t))
            .collect::<Vec<_>>(),
        vec!["smart", "soft", "soft", "weak", "weak"]
    );
    assert_eq!(
        tiers(&[0.9, 0.2], 1)
            .iter()
            .map(|t| label(*t))
            .collect::<Vec<_>>(),
        vec!["smart", "weak"]
    );
}

#[test]
fn min_results_floors_results_not_tiers() {
    let scores = [0.9, 0.5, 0.4, 0.3];
    assert_eq!(tiers(&scores, 1), tiers(&scores, 5));
}
