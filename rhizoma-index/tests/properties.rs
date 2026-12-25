//! Property-based tests: rebuild equals fresh build for the in-memory index and
//! for the FTS5 derived tables (ADR-007).

mod common;

use common::record;
use proptest::prelude::*;
use rhizoma_domain::MemoryRecord;
use rhizoma_index::{
    InvertedIndex, ensure_fts5_schema, index_record, rebuild_from, search_bm25, verify_index,
};
use rusqlite::Connection;

fn word_strategy() -> impl Strategy<Value = String> {
    prop::sample::select(vec![
        "rust".to_string(),
        "RUST".to_string(),
        "memory".to_string(),
        "Café".to_string(),
        "cafe".to_string(),
        "vec_tor".to_string(),
        "向量".to_string(),
        "delta".to_string(),
        "the".to_string(),
        "alpha-beta".to_string(),
    ])
}

fn tag_strategy() -> impl Strategy<Value = String> {
    prop::sample::select(vec![
        "Rust".to_string(),
        "rust".to_string(),
        "#Memory".to_string(),
        "café".to_string(),
        "core".to_string(),
    ])
}

fn corpus_strategy() -> impl Strategy<Value = Vec<MemoryRecord>> {
    prop::collection::vec(
        (
            prop::collection::vec(word_strategy(), 0..5),
            prop::collection::vec(tag_strategy(), 0..3),
        ),
        0..8,
    )
    .prop_map(|specs| {
        specs
            .into_iter()
            .enumerate()
            .map(|(position, (words, tags))| {
                let content = if words.is_empty() {
                    format!("filler{position}")
                } else {
                    words.join(" ")
                };
                let tag_refs: Vec<&str> = tags.iter().map(String::as_str).collect();
                record(
                    &format!("doc-{position}"),
                    &content,
                    &tag_refs,
                    100 + position as i64,
                )
            })
            .collect()
    })
}

fn config() -> ProptestConfig {
    ProptestConfig {
        cases: 24,
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

fn derived_dump(conn: &Connection) -> Vec<(String, String, String, i64, i64)> {
    let mut statement = conn
        .prepare(
            "SELECT record_id, content, tags, updated_at_ms, fingerprint \
             FROM derived_fts_records ORDER BY record_id",
        )
        .expect("select derived rows");
    statement
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, i64>(3)?,
                row.get::<_, i64>(4)?,
            ))
        })
        .expect("map derived rows")
        .collect::<Result<Vec<_>, _>>()
        .expect("collect derived rows")
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn rebuild_equals_build_for_the_inverted_index(corpus in corpus_strategy()) {
        let built = InvertedIndex::build(&corpus);

        let mut rebuilt = InvertedIndex::new();
        rebuilt.rebuild(&corpus);
        prop_assert_eq!(built.rebuild_report(), rebuilt.rebuild_report());
        prop_assert_eq!(built.terms(), rebuilt.terms());
        for term in built.terms() {
            prop_assert_eq!(built.postings(&term), rebuilt.postings(&term));
        }

        // A dirty index that carried stale rows must rebuild to the identical state.
        let stale = vec![
            record("ghost", "stale content", &["Junk"], 1),
            record("doc-0", "stale content", &[], 2),
        ];
        let mut dirty = InvertedIndex::build(&stale);
        let report = dirty.rebuild(&corpus);
        prop_assert_eq!(report, built.rebuild_report());
        prop_assert_eq!(dirty.terms(), built.terms());
        for term in built.terms() {
            prop_assert_eq!(dirty.postings(&term), built.postings(&term));
        }
        prop_assert!(built.verify(&corpus).is_clean());

        for query in ["rust", "memory cafe", "vec tor", "alpha beta", "zzz"] {
            prop_assert_eq!(
                built.search_exact_keyword(query, None),
                dirty.search_exact_keyword(query, None)
            );
            prop_assert_eq!(
                built.search_exact_keyword(query, Some(2)),
                dirty.search_exact_keyword(query, Some(2))
            );
        }
    }

    #[test]
    fn rebuild_equals_fresh_build_for_the_fts5_tables(corpus in corpus_strategy()) {
        let fresh = Connection::open_in_memory().expect("in-memory connection");
        ensure_fts5_schema(&fresh).expect("schema");
        for rec in &corpus {
            index_record(&fresh, rec).expect("index record");
        }

        let rebuilt = Connection::open_in_memory().expect("in-memory connection");
        ensure_fts5_schema(&rebuilt).expect("schema");
        index_record(&rebuilt, &record("ghost", "stale content", &["Junk"], 1)).expect("junk row");
        rebuild_from(&rebuilt, &corpus).expect("rebuild derived index");

        prop_assert_eq!(derived_dump(&rebuilt), derived_dump(&fresh));
        prop_assert!(verify_index(&rebuilt, &corpus).expect("verify").is_clean());
        for query in ["rust", "memory cafe", "vec tor", "alpha beta", "zzz"] {
            prop_assert_eq!(
                search_bm25(&rebuilt, query, None).expect("query rebuilt"),
                search_bm25(&fresh, query, None).expect("query fresh")
            );
        }
    }
}
