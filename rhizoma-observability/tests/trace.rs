//! Per-stage retrieval trace artifact (FASE 8): ids, scores, latency, counts
//! and digests only — never query text or memory content, redacted by
//! construction.

use rhizoma_observability::{
    KEYWORD_ONLY_DISCLOSURE, MAX_TRACE_SCORES, RetrievalTrace, TRACE_SCHEMA_ID, TraceStageName,
};

fn score_pairs(count: usize) -> Vec<(String, f64)> {
    (0..count)
        .map(|index| (format!("rec-{index:04}"), (index as f64) / 10.0))
        .collect()
}

#[test]
fn trace_artifact_carries_ids_scores_latency_counts_and_digests_only() {
    let mut trace = RetrievalTrace::new("deployment runbook", false, false);
    assert_eq!(trace.schema(), TRACE_SCHEMA_ID);
    assert_eq!(trace.query_digest().len(), 16);
    assert!(
        trace
            .query_digest()
            .chars()
            .all(|ch| ch.is_ascii_hexdigit())
    );
    assert!(!trace.has_vectors());
    assert_eq!(trace.disclosure(), KEYWORD_ONLY_DISCLOSURE);

    trace
        .stage(TraceStageName::Candidates, 1.5, 12, &[])
        .stage(TraceStageName::Scoring, 2.25, 3, &score_pairs(3))
        .stage(TraceStageName::Ranking, 0.5, 2, &score_pairs(2))
        .count("matched", 3)
        .count("returned", 2)
        .count("capped", 1)
        .digest("top_id", "rec-0000");

    assert_eq!(trace.stages().len(), 3);
    assert_eq!(trace.stages()[0].name(), TraceStageName::Candidates);
    assert_eq!(trace.stages()[1].latency_ms(), 2.25);
    assert_eq!(trace.stages()[1].scores().len(), 3);
    assert_eq!(trace.counts()["matched"], 3);
    assert_eq!(trace.digests()["top_id"].len(), 16);

    let json = serde_json::to_value(&trace).expect("trace serializes");
    assert_eq!(json["schema"], TRACE_SCHEMA_ID);
    assert_eq!(json["has_vectors"], false);
    assert_eq!(json["stages"][0]["stage"], "candidates");
    assert_eq!(json["stages"][1]["latency_ms"], 2.25);
    assert_eq!(json["stages"][1]["scores"][0]["id"], "rec-0000");
    assert_eq!(json["stages"][1]["scores"][0]["score"], 0.0);
    assert_eq!(json["counts"]["matched"], 3);
    assert_eq!(json["digests"]["top_id"], trace.digests()["top_id"]);
    assert!(json.get("title").is_none());
    assert!(json.get("content").is_none());
    assert!(json.get("query").is_none());
}

#[test]
fn keyword_only_disclosure_is_used_where_semantics_are_absent() {
    let keyword = RetrievalTrace::new("deployment", false, false);
    assert_eq!(keyword.disclosure(), KEYWORD_ONLY_DISCLOSURE);
    assert!(keyword.disclosure().contains("keyword-only"));
    assert!(keyword.disclosure().contains("no semantic provider"));

    let semantic = RetrievalTrace::new("deployment", false, true);
    assert_ne!(semantic.disclosure(), KEYWORD_ONLY_DISCLOSURE);
    assert!(semantic.disclosure().contains("semantic"));
}

#[test]
fn trace_never_contains_query_text_or_record_content() {
    let query = "SUPERSECRETQUERYVALUE and deployment";
    let content = "sk-live-SECRETRECORDCONTENT1234567890";
    let mut trace = RetrievalTrace::new(query, false, false);
    trace
        .stage(TraceStageName::Candidates, 1.0, 1, &[])
        .stage(
            TraceStageName::Scoring,
            1.0,
            1,
            &[("rec-a".to_string(), 2.0)],
        )
        .count("matched", 1)
        .digest("record_content", content);

    assert!(!trace.query_digest().contains(query));
    let rendered = serde_json::to_string(&trace).expect("trace serializes");
    assert!(!rendered.contains(query));
    assert!(!rendered.contains("SUPERSECRETQUERYVALUE"));
    assert!(!rendered.contains(content));
    assert!(!rendered.contains("SECRETRECORDCONTENT"));
    assert!(!rendered.contains("deployment"));
    for forbidden_key in ["\"content\"", "\"title\"", "\"message\"", "\"query\""] {
        assert!(
            !rendered.contains(forbidden_key),
            "trace has no {forbidden_key} key"
        );
    }
    assert!(rendered.contains("rec-a"));
}

#[test]
fn scores_are_bounded_and_truncation_is_reported() {
    let mut trace = RetrievalTrace::new("deployment", false, false);
    let many = score_pairs(MAX_TRACE_SCORES + 20);
    trace.stage(TraceStageName::Scoring, 1.0, many.len(), &many);

    let stage = &trace.stages()[0];
    assert_eq!(stage.scores().len(), MAX_TRACE_SCORES);
    assert_eq!(stage.scores_total(), MAX_TRACE_SCORES + 20);
    assert!(stage.scores_truncated());

    let json = serde_json::to_value(&trace).expect("trace serializes");
    assert_eq!(json["stages"][0]["scores_total"], MAX_TRACE_SCORES + 20);
    assert_eq!(json["stages"][0]["scores_truncated"], true);
    assert_eq!(
        json["stages"][0]["scores"].as_array().map(Vec::len),
        Some(MAX_TRACE_SCORES)
    );
}

#[test]
fn ids_are_bounded_and_non_finite_numbers_are_clamped() {
    let long_id = "i".repeat(300);
    let mut trace = RetrievalTrace::new("deployment", false, false);
    trace
        .stage(
            TraceStageName::Scoring,
            f64::NAN,
            1,
            &[
                (long_id.clone(), f64::INFINITY),
                ("rec-b".to_string(), f64::NAN),
                ("rec-c".to_string(), 2.5),
            ],
        )
        .stage(TraceStageName::Ranking, -3.0, 1, &[]);

    let stage = &trace.stages()[0];
    assert_eq!(stage.scores()[0].id().len(), 128);
    assert_eq!(stage.scores()[0].score(), 0.0);
    assert_eq!(stage.scores()[1].score(), 0.0);
    assert_eq!(stage.scores()[2].score(), 2.5);
    assert_eq!(stage.latency_ms(), 0.0);

    let ranking = &trace.stages()[1];
    assert_eq!(ranking.latency_ms(), 0.0);
    let rendered = serde_json::to_string(&trace).expect("trace serializes");
    assert!(!rendered.contains("NaN"), "no NaN reaches JSON: {rendered}");
    assert!(
        !rendered.contains("inf"),
        "no infinity reaches JSON: {rendered}"
    );
}

#[test]
fn invalid_metric_names_never_become_trace_counts_or_digest_keys() {
    let mut trace = RetrievalTrace::new("deployment", false, false);
    trace
        .count("has space", 1)
        .count("sk-live-abcdefgh12345678", 1)
        .digest("bad/key", "payload")
        .count("matched", 1);

    assert!(trace.counts().contains_key("matched"));
    assert_eq!(trace.counts().len(), 1);
    assert!(trace.digests().is_empty());
    let rendered = serde_json::to_string(&trace).expect("trace serializes");
    assert!(!rendered.contains("has space"));
    assert!(!rendered.contains("sk-live"));
    assert!(!rendered.contains("bad/key"));
}

#[test]
fn trace_digest_is_deterministic_and_roundtrips_through_json() {
    let mut first = RetrievalTrace::new("deployment", false, false);
    let mut second = RetrievalTrace::new("deployment", false, false);
    first
        .stage(TraceStageName::Candidates, 0.25, 2, &[])
        .count("matched", 2)
        .digest("query", "deployment");
    second
        .stage(TraceStageName::Candidates, 0.25, 2, &[])
        .count("matched", 2)
        .digest("query", "deployment");
    assert_eq!(
        serde_json::to_string(&first).unwrap(),
        serde_json::to_string(&second).unwrap()
    );
    assert_eq!(first.digests()["query"], second.digests()["query"]);
    assert_eq!(first.query_digest(), second.query_digest());
}
