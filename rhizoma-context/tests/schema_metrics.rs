//! Deterministic schema measurement helpers, migrated from the audited
//! `src/rhizoma/memory/memory_schema.py` (`gist_coverage`, `gist_coverage_all`,
//! `compression_ratio`).

use rhizoma_context::gist::{EpisodeRow, SchemaRecord, derive_schemas_with};
use rhizoma_context::schema_metrics::{compression_ratio, gist_coverage, gist_coverage_all};
use rhizoma_domain::MemoryId;

fn id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid memory id")
}

fn episode(id_raw: &str, title: &str, content: &str, tags: &[&str]) -> EpisodeRow {
    EpisodeRow::new(
        id(id_raw),
        title,
        content,
        tags.iter().map(|tag| (*tag).to_string()).collect(),
    )
    .expect("valid episode row")
}

fn hand_built(id_raw: &str, gist: &str, source_ids: &[&str]) -> SchemaRecord {
    SchemaRecord {
        id: id(id_raw),
        topic: "grp".to_string(),
        gist: gist.to_string(),
        source_ids: source_ids.iter().map(|raw| id(raw)).collect(),
        tags: vec!["grp".to_string()],
        token_count: gist.split_whitespace().count(),
    }
}

fn pinned_schema() -> (Vec<EpisodeRow>, SchemaRecord) {
    let episodes = vec![
        episode("e1", "First", "alpha beta", &["grp"]),
        episode("e2", "Second", "alpha beta gamma", &["grp"]),
    ];
    let schemas = derive_schemas_with(&episodes, 2, 2).expect("derives schema");
    assert_eq!(schemas.len(), 1);
    assert_eq!(schemas[0].gist, "alpha beta");
    (episodes, schemas[0].clone())
}

#[test]
fn gist_coverage_is_the_exact_occurrence_weighted_fraction() {
    let (episodes, schema) = pinned_schema();
    // Source tokens: alpha(2) beta(2) gamma(1) = 5 occurrences; the gist
    // covers alpha and beta = 4 of them.
    assert_eq!(
        gist_coverage(&episodes, &schema).expect("measures"),
        4.0 / 5.0
    );
}

#[test]
fn gist_coverage_boundaries_are_zero_and_one() {
    // Full coverage: the gist carries every source token.
    let episodes = vec![episode("e1", "First", "alpha", &["grp"])];
    let full = derive_schemas_with(&episodes, 1, 10).expect("derives");
    assert_eq!(gist_coverage(&episodes, &full[0]).expect("measures"), 1.0);

    // Zero boundary: sources whose content carries no tokens at all.
    let stopword_only = vec![episode("e1", "First", "the of", &["grp"])];
    let hand = hand_built("schema:grp", "alpha", &["e1"]);
    assert_eq!(gist_coverage(&stopword_only, &hand).expect("measures"), 0.0);

    // An unknown source id is no source: no evidence to cover, 0.0.
    let unknown = hand_built("schema:grp", "alpha", &["nope"]);
    assert_eq!(gist_coverage(&episodes, &unknown).expect("measures"), 0.0);
    assert_eq!(gist_coverage(&[], &hand).expect("measures"), 0.0);
}

#[test]
fn gist_coverage_ignores_non_source_episodes_and_episode_order() {
    let (mut episodes, schema) = pinned_schema();
    episodes.push(episode("e9", "Outsider", "gamma delta", &["other"]));
    assert_eq!(
        gist_coverage(&episodes, &schema).expect("measures"),
        4.0 / 5.0
    );
    episodes.reverse();
    assert_eq!(
        gist_coverage(&episodes, &schema).expect("measures"),
        4.0 / 5.0
    );
}

#[test]
fn gist_coverage_all_is_per_schema_and_ordered() {
    let episodes = vec![
        episode("e1", "A", "alpha beta", &["grp"]),
        episode("e2", "B", "alpha beta gamma", &["grp"]),
        episode("e3", "C", "alpha delta", &["other"]),
        episode("e4", "D", "alpha epsilon", &["other"]),
    ];
    let schemas = derive_schemas_with(&episodes, 2, 2).expect("derives");
    let coverage = gist_coverage_all(&episodes, &schemas).expect("measures");
    assert_eq!(coverage.len(), schemas.len());
    assert_eq!(coverage.len(), 2);
    for (measured, schema) in coverage.iter().zip(schemas.iter()) {
        assert_eq!(
            *measured,
            gist_coverage(&episodes, schema).expect("measures")
        );
        assert!((0.0..=1.0).contains(measured));
    }
    assert!(
        gist_coverage_all(&episodes, &[])
            .expect("measures")
            .is_empty()
    );
}

#[test]
fn compression_ratio_is_schema_tokens_over_source_tokens() {
    let (episodes, schema) = pinned_schema();
    // Schema tokens: 2; episode tokens: 2 + 3 = 5.
    assert_eq!(
        compression_ratio(&episodes, &schema).expect("measures"),
        2.0 / 5.0
    );

    // A derived gist is a subset of its sources' tokens: bounded by 1.0.
    let full = derive_schemas_with(&episodes, 1, 10).expect("derives");
    for record in &full {
        assert!(compression_ratio(&episodes, record).expect("measures") <= 1.0);
    }

    // Zero boundary: sources without tokens.
    let stopword_only = vec![episode("e1", "First", "the of", &["grp"])];
    let hand = hand_built("schema:grp", "alpha", &["e1"]);
    assert_eq!(
        compression_ratio(&stopword_only, &hand).expect("measures"),
        0.0
    );
    assert_eq!(compression_ratio(&[], &hand).expect("measures"), 0.0);

    // Hand-built records are not clamped above 1.0: report what the data says.
    let over = hand_built("schema:grp", "alpha beta gamma", &["e1"]);
    let single = vec![episode("e1", "First", "alpha", &["grp"])];
    assert!(compression_ratio(&single, &over).expect("measures") > 1.0);
}

#[test]
fn duplicate_episode_ids_are_refused_loudly() {
    let duplicated = vec![
        episode("e1", "First", "alpha beta", &["grp"]),
        episode("e1", "Second", "alpha beta", &["grp"]),
    ];
    let schema = hand_built("schema:grp", "alpha", &["e1"]);
    let coverage_error = gist_coverage(&duplicated, &schema).expect_err("refuses");
    assert!(coverage_error.to_string().contains("duplicate episode id"));
    let ratio_error = compression_ratio(&duplicated, &schema).expect_err("refuses");
    assert!(ratio_error.to_string().contains("duplicate episode id"));
    let all_error = gist_coverage_all(&duplicated, &[schema]).expect_err("refuses");
    assert!(all_error.to_string().contains("duplicate episode id"));
}

#[test]
fn an_episode_needs_a_non_blank_title() {
    let mut bad = episode("e1", "First", "alpha beta", &["grp"]);
    bad.title = "   ".to_string();
    let schema = hand_built("schema:grp", "alpha", &["e1"]);
    let error = gist_coverage(&[bad], &schema).expect_err("refuses");
    assert!(error.to_string().contains("title"));
}

#[test]
fn metrics_are_deterministic_across_repeated_runs() {
    let (episodes, schema) = pinned_schema();
    let first = (
        gist_coverage(&episodes, &schema).expect("measures"),
        compression_ratio(&episodes, &schema).expect("measures"),
    );
    for _ in 0..5 {
        let again = (
            gist_coverage(&episodes, &schema).expect("measures"),
            compression_ratio(&episodes, &schema).expect("measures"),
        );
        assert_eq!(first, again);
    }
}
