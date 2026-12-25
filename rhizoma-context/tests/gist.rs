//! Deterministic episode->gist derivation migrated from the audited
//! `memory_schema.derive_schemas` (`schema_derive`).

use rhizoma_context::*;
use rhizoma_domain::MemoryId;

fn id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid memory id")
}

fn row(id_raw: &str, title: &str, content: &str, tags: &[&str]) -> EpisodeRow {
    EpisodeRow::new(
        id(id_raw),
        title,
        content,
        tags.iter().map(|tag| (*tag).to_string()).collect(),
    )
    .expect("valid episode row")
}

#[test]
fn tokenize_is_lowercase_alphanumeric_minus_stopwords() {
    assert_eq!(
        tokenize("The Deploy-Ops runs now"),
        vec!["deploy", "ops", "runs", "now"]
    );
    assert_eq!(tokenize("de la el y o que"), Vec::<String>::new());
    assert_eq!(tokenize("a_b c1"), vec!["a_b", "c1"]);
}

#[test]
fn slug_collapses_non_alphanumerics_and_trims() {
    assert_eq!(slug("Deploy Ops"), "deploy-ops");
    assert_eq!(slug("  deploy-ops!! "), "deploy-ops");
    assert_eq!(slug("///"), "");
}

#[test]
fn empty_input_yields_no_schemas() {
    assert!(derive_schemas(&[]).expect("empty is fine").is_empty());
}

#[test]
fn groups_by_tag_slug_and_derives_the_frequency_gist() {
    let rows = vec![
        row("ep-1", "First", "alpha alpha beta", &["Deploy Ops"]),
        row("ep-2", "Second", "alpha beta gamma", &["deploy-ops"]),
    ];
    let schemas = derive_schemas(&rows).expect("derives");
    assert_eq!(schemas.len(), 1);
    let schema = &schemas[0];
    assert_eq!(schema.id, id("schema:deploy-ops"));
    assert_eq!(schema.topic, "Deploy Ops");
    assert_eq!(schema.gist, "alpha beta gamma");
    assert_eq!(schema.source_ids, vec![id("ep-1"), id("ep-2")]);
    assert_eq!(schema.tags, vec!["Deploy Ops", "deploy-ops"]);
    assert_eq!(schema.token_count, 3);
}

#[test]
fn a_group_below_min_support_is_skipped() {
    let rows = vec![row("ep-1", "First", "alpha beta", &["solo-tag"])];
    assert!(derive_schemas(&rows).expect("derives").is_empty());
}

#[test]
fn an_untagged_episode_is_skipped() {
    let rows = vec![
        row("ep-1", "First", "alpha beta", &[]),
        row("ep-2", "Second", "alpha beta", &[]),
    ];
    assert!(derive_schemas(&rows).expect("derives").is_empty());
}

#[test]
fn empty_content_is_filtered_not_an_error() {
    let rows = vec![
        row("ep-1", "First", "   ", &["ops"]),
        row("ep-2", "Second", "alpha beta", &["ops"]),
        row("ep-3", "Third", "alpha beta", &["ops"]),
    ];
    let schemas = derive_schemas(&rows).expect("derives");
    assert_eq!(schemas.len(), 1);
    assert_eq!(schemas[0].source_ids, vec![id("ep-2"), id("ep-3")]);
}

#[test]
fn schemas_are_ordered_by_topic_then_id() {
    let rows = vec![
        row("ep-1", "A", "beta beta", &["zebra"]),
        row("ep-2", "B", "beta beta", &["zebra"]),
        row("ep-3", "C", "alpha alpha", &["Alpha"]),
        row("ep-4", "D", "alpha alpha", &["Alpha"]),
    ];
    let schemas = derive_schemas(&rows).expect("derives");
    let topics: Vec<&str> = schemas.iter().map(|s| s.topic.as_str()).collect();
    assert_eq!(topics, vec!["Alpha", "zebra"]);
}

#[test]
fn the_gist_is_cut_at_max_gist_tokens() {
    let rows = vec![
        row("ep-1", "A", "one two three four", &["ops"]),
        row("ep-2", "B", "one two three four", &["ops"]),
    ];
    let schemas = derive_schemas_with(&rows, 2, 2).expect("derives");
    assert_eq!(schemas[0].gist, "one two");
    assert_eq!(schemas[0].token_count, 2);
}

#[test]
fn a_non_positive_max_gist_tokens_is_refused() {
    let rows = vec![row("ep-1", "A", "one", &["ops"])];
    let error = derive_schemas_with(&rows, 2, 0).expect_err("refuses");
    assert!(error.to_string().contains("max_gist_tokens"));
}

#[test]
fn duplicate_episode_ids_are_refused() {
    let rows = vec![
        row("ep-1", "A", "one two", &["ops"]),
        row("ep-1", "B", "one two", &["ops"]),
    ];
    let error = derive_schemas(&rows).expect_err("refuses");
    assert!(error.to_string().contains("duplicate episode id"));
}

#[test]
fn an_episode_row_needs_a_non_blank_title() {
    let error = EpisodeRow::new(id("ep-1"), "  ", "content", Vec::new()).expect_err("refuses");
    assert!(error.to_string().contains("title"));
}

#[test]
fn derivation_is_deterministic_under_input_permutation() {
    let rows = vec![
        row("ep-1", "A", "alpha beta", &["ops"]),
        row("ep-2", "B", "beta gamma", &["ops"]),
    ];
    let mut reversed = rows.clone();
    reversed.reverse();
    assert_eq!(
        derive_schemas(&rows).expect("derives"),
        derive_schemas(&reversed).expect("derives")
    );
}
