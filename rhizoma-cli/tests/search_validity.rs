//! Contract tests of the additive `rhiz search --validity-at-ms` annotation:
//! the closed validity vocabulary, the half-open boundaries, explicit
//! supersession vs plain invalidation, the unchanged default document and
//! ranking, and the batch refusal.

mod common;

use common::{Sandbox, run as rhiz_run, run_stdin};
use rhizoma_domain::{
    AgentId, KindBody, MemoryId, MemoryKind, MemoryRecord, MemoryStatus, Scope, SemanticBody,
    SourceRef, Timestamp,
};
use rhizoma_storage::{Store, StoreConfig};

/// Fixed record time of every seeded record (2023-11-14T22:13:20Z).
const T0: i64 = 1_700_000_000_000;

fn store(sandbox: &Sandbox) -> Store {
    Store::open(&sandbox.store, StoreConfig::default()).expect("open store")
}

fn record(id: &str, content: &str, created_at_ms: i64) -> MemoryRecord {
    let id = MemoryId::new(id).expect("id");
    let owner = AgentId::new("test-agent").expect("agent");
    let source = SourceRef::new("rhiz-test", None, Some(id.to_string())).expect("source");
    MemoryRecord::new(
        id,
        content,
        MemoryKind::Semantic,
        KindBody::Semantic(SemanticBody::new("wheels", content, None).expect("body")),
        Scope::Global,
        owner,
        source,
        Timestamp::from_millis(created_at_ms).expect("ts"),
    )
    .expect("record")
}

fn seed(
    sandbox: &Sandbox,
    id: &str,
    content: &str,
    created_at_ms: i64,
    valid_from_ms: Option<i64>,
) {
    let mut record = record(id, content, created_at_ms);
    if let Some(from) = valid_from_ms {
        record.bi_temporal = record
            .bi_temporal
            .with_validity(Some(Timestamp::from_millis(from).expect("from")), None)
            .expect("validity");
    }
    store(sandbox).put(&record).expect("put");
}

fn search(sandbox: &Sandbox, extra: &[&str]) -> serde_json::Value {
    let store = sandbox.store_str();
    let mut args = vec!["search", "--store", store.as_str(), "--query", "wheels"];
    args.extend(extra);
    rhiz_run(sandbox, &args).expect_ok()
}

fn state_at(document: &serde_json::Value, id: &str) -> String {
    document["results"]
        .as_array()
        .expect("results")
        .iter()
        .find(|hit| hit["id"] == id)
        .unwrap_or_else(|| panic!("hit {id} missing: {document}"))["validity"]["state"]
        .as_str()
        .expect("state")
        .to_string()
}

fn usage_stderr(sandbox: &Sandbox, store: &str, value: &str) -> String {
    rhiz_run(
        sandbox,
        &[
            "search",
            "--store",
            store,
            "--query",
            "wheels",
            "--validity-at-ms",
            value,
        ],
    )
    .expect_usage()
}

#[test]
fn validity_annotation_reports_current_with_the_domain_boundaries() {
    let sandbox = Sandbox::new("validity-current");
    seed(&sandbox, "valid-current", "wheels keep turning", T0, None);
    let at = T0 + 5;
    let validity =
        &search(&sandbox, &["--validity-at-ms", &at.to_string()])["results"][0]["validity"];
    assert_eq!(validity["at_ms"], at);
    assert_eq!(validity["state"], "current");
    assert_eq!(validity["record_time_ms"], T0);
    assert!(validity["valid_from_ms"].is_null());
    assert!(validity["invalidated_at_ms"].is_null());
    let keys: Vec<&str> = validity
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        [
            "at_ms",
            "invalidated_at_ms",
            "record_time_ms",
            "state",
            "valid_from_ms"
        ],
        "the annotation is a closed additive key set"
    );
}

#[test]
fn a_bounded_decision_expires_without_implying_supersession() {
    let sandbox = Sandbox::new("validity-expiry");
    let end = Timestamp::from_millis(T0 + 10).unwrap();
    for (id, from) in [("bounded", None), ("point", Some(end))] {
        let mut row = record(id, &format!("wheels {id}"), T0);
        row.bi_temporal = row.bi_temporal.with_validity(from, Some(end)).unwrap();
        store(&sandbox).put(&row).unwrap();
    }
    let query = |ms: i64| search(&sandbox, &["--validity-at-ms", &ms.to_string()]);
    let before = query(T0 + 9);
    assert_eq!(state_at(&before, "bounded"), "current");
    assert_eq!(state_at(&before, "point"), "not_yet_valid");
    let at = query(T0 + 10);
    assert_eq!(state_at(&at, "bounded"), "expired");
    assert_eq!(state_at(&at, "point"), "current");
    for hit in at["results"].as_array().unwrap() {
        assert_eq!(hit["validity"]["valid_until_ms"], T0 + 10);
    }
    assert_eq!(state_at(&query(T0 + 11), "point"), "expired");
}

#[test]
fn validity_annotation_distinguishes_supersession_from_plain_invalidation() {
    let sandbox = Sandbox::new("validity-closed");
    seed(&sandbox, "valid-super", "wheels one", T0, None);
    // Plain invalidation: closed at an instant without the explicit
    // Superseded status (a reversible quarantine closure), a state the
    // domain allows.
    let mut plain = record("valid-plain", "wheels two", T0);
    plain.status = MemoryStatus::Quarantined;
    plain.bi_temporal.invalidated_at = Some(Timestamp::from_millis(T0 + 10).expect("ts"));
    plain.validate().expect("valid plain closure");
    store(&sandbox).put(&plain).expect("put plain");
    store(&sandbox)
        .invalidate(
            &MemoryId::new("valid-super").expect("id"),
            Timestamp::from_millis(T0 + 10).expect("ts"),
        )
        .expect("invalidate");
    let after = search(&sandbox, &["--validity-at-ms", &(T0 + 20).to_string()]);
    assert_eq!(state_at(&after, "valid-super"), "superseded");
    assert_eq!(state_at(&after, "valid-plain"), "invalidated");
    // Before the closing instant both are still current knowledge.
    let before = search(&sandbox, &["--validity-at-ms", &(T0 + 5).to_string()]);
    assert_eq!(state_at(&before, "valid-super"), "current");
    assert_eq!(state_at(&before, "valid-plain"), "current");
}

#[test]
fn validity_boundaries_are_half_open_on_record_time_and_invalidation() {
    let sandbox = Sandbox::new("validity-boundary");
    seed(&sandbox, "valid-edge", "wheels at the boundary", T0, None);
    store(&sandbox)
        .invalidate(
            &MemoryId::new("valid-edge").expect("id"),
            Timestamp::from_millis(T0 + 10).expect("ts"),
        )
        .expect("invalidate");
    let state = |ms: i64| {
        state_at(
            &search(&sandbox, &["--validity-at-ms", &ms.to_string()]),
            "valid-edge",
        )
    };
    assert_eq!(state(T0 - 1), "not_yet_recorded");
    assert_eq!(state(T0), "current", "record_time is inclusive");
    assert_eq!(state(T0 + 9), "current", "the window is half-open");
    assert_eq!(
        state(T0 + 10),
        "superseded",
        "the closing instant is closed"
    );
}

#[test]
fn validity_annotation_reports_a_future_validity_window_and_includes_its_start() {
    let sandbox = Sandbox::new("validity-window");
    seed(
        &sandbox,
        "valid-window",
        "wheels from the future",
        T0,
        Some(T0 + 100),
    );
    let inside = search(&sandbox, &["--validity-at-ms", &(T0 + 50).to_string()]);
    assert_eq!(inside["results"][0]["validity"]["state"], "not_yet_valid");
    assert_eq!(inside["results"][0]["validity"]["valid_from_ms"], T0 + 100);
    let start = search(&sandbox, &["--validity-at-ms", &(T0 + 100).to_string()]);
    assert_eq!(
        start["results"][0]["validity"]["state"], "current",
        "valid_from is inclusive"
    );
}

#[test]
fn the_default_document_and_the_ranking_are_unchanged_by_the_annotation() {
    let sandbox = Sandbox::new("validity-preserve");
    seed(&sandbox, "valid-a", "wheels and deployment", T0, None);
    seed(&sandbox, "valid-b", "wheels again", T0, None);
    let plain = search(&sandbox, &[]);
    let annotated = search(&sandbox, &["--validity-at-ms", &(T0 + 1).to_string()]);
    let plain_hits = plain["results"].as_array().expect("results");
    let annotated_hits = annotated["results"].as_array().expect("results");
    assert_eq!(plain_hits.len(), annotated_hits.len());
    for (plain_hit, annotated_hit) in plain_hits.iter().zip(annotated_hits) {
        assert!(
            plain_hit.get("validity").is_none(),
            "the default document carries no annotation: {plain_hit}"
        );
        let mut stripped = annotated_hit.as_object().expect("object").clone();
        stripped.remove("validity");
        assert_eq!(
            &serde_json::Value::Object(stripped),
            plain_hit,
            "every frozen key keeps its value; ranking is unchanged"
        );
    }
    assert_eq!(
        plain["plan_trace"]["plan_id"], annotated["plan_trace"]["plan_id"],
        "the plan decision is unchanged"
    );
}

#[test]
fn batch_refuses_validity_at_ms_as_a_usage_error() {
    let sandbox = Sandbox::new("validity-batch");
    seed(&sandbox, "valid-batch", "wheels", T0, None);
    let run = run_stdin(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--batch",
            "--validity-at-ms",
            "123",
        ],
        "{\"query\":\"wheels\"}\n",
    );
    let stderr = run.expect_usage();
    assert!(stderr.contains("--validity-at-ms"), "{stderr}");
    assert!(stderr.contains("--batch"), "{stderr}");
}

#[test]
fn validity_at_ms_rejects_non_integers_and_out_of_range_values() {
    let sandbox = Sandbox::new("validity-arg");
    seed(&sandbox, "valid-arg", "wheels", T0, None);
    let store = sandbox.store_str();
    let stderr = usage_stderr(&sandbox, store.as_str(), "abc");
    assert!(
        stderr.contains("--validity-at-ms must be an integer"),
        "{stderr}"
    );
    let stderr = usage_stderr(&sandbox, store.as_str(), "9223372036854775807");
    assert!(
        stderr.contains("--validity-at-ms must be within"),
        "{stderr}"
    );
}

#[test]
fn the_annotation_never_exposes_successor_ids_or_record_references() {
    let sandbox = Sandbox::new("validity-leak");
    seed(&sandbox, "valid-old", "wheels the old way", T0, None);
    seed(&sandbox, "valid-new", "wheels the new way", T0 + 10, None);
    store(&sandbox)
        .invalidate(
            &MemoryId::new("valid-old").expect("id"),
            Timestamp::from_millis(T0 + 5).expect("ts"),
        )
        .expect("invalidate");
    let document = search(&sandbox, &["--validity-at-ms", &(T0 + 20).to_string()]);
    let old = document["results"]
        .as_array()
        .expect("results")
        .iter()
        .find(|hit| hit["id"] == "valid-old")
        .expect("old hit");
    let text = serde_json::to_string(&old["validity"]).expect("serialize");
    assert!(!text.contains("valid-new"), "no successor id leaks: {text}");
    assert!(!text.contains("reference"), "{text}");
    assert!(!text.contains("relation"), "{text}");
}
