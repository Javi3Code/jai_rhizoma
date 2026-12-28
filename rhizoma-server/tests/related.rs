//! Service-layer tests for the two FASE 4 T2 gaps: the `find_related` semantic
//! neighbourhood port (closed degraded reasons, frozen rows, deterministic
//! ordering, scope denial) and the `smart_search` caller pool + scope filter.

use std::sync::Arc;

use rhizoma_domain::{
    AgentId, Clock, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, RhizomaSettings,
    Scope, SourceRef, Timestamp,
};
use rhizoma_observability::{InMemorySink, ObservabilityConfig, ObserverHandle};
use rhizoma_server::service::{
    CandidateRow, FindRelatedRequest, RelatedDegradedReason, ScopeFilter, parse_candidate_rows,
};
use rhizoma_server::state::{
    LocalHashSimilarity, NeighbourCandidate, NeighbourScore, SimilarityPort,
};
use rhizoma_server::{AppParts, AppState, RetrievalProviders, ServerError};
use rhizoma_storage::{Store, StoreConfig};
use serde_json::{Value, json};
use tempfile::TempDir;

const AGENT: &str = "local";
const CREATED_MS: i64 = 1_600_000_000_000;

fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("valid agent id")
}

fn mem_id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid memory id")
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_millis(CREATED_MS).expect("valid timestamp")
    }
}

fn record(id: &str, content: &str, owner: &str, scope: Scope) -> MemoryRecord {
    let owner_id = agent(owner);
    MemoryRecord::new(
        mem_id(id),
        content,
        MemoryKind::Episodic,
        KindBody::Episodic(
            EpisodicBody::new(
                "session-1",
                vec![owner_id.clone()],
                vec!["turn".to_string()],
                None,
            )
            .expect("valid episodic body"),
        ),
        scope,
        owner_id,
        SourceRef::new("rhizoma", None, None).expect("valid source"),
        Timestamp::from_millis(CREATED_MS).expect("valid timestamp"),
    )
    .expect("valid record")
}

/// A composed service state over a fresh temp store.
struct Fixture {
    _dir: TempDir,
    state: Arc<AppState>,
}

fn compose_fixture(similarity: Option<Arc<dyn SimilarityPort>>) -> Fixture {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = Arc::new(
        Store::open(dir.path().join("store.sqlite3"), StoreConfig::default()).expect("store opens"),
    );
    let observer = ObserverHandle::from_sink(ObservabilityConfig::default(), InMemorySink::new(16))
        .expect("valid observer config");
    let providers = RetrievalProviders::keyword_only(Arc::clone(&store));
    let state = AppState::compose_with_similarity(
        AppParts {
            store,
            settings: RhizomaSettings::default(),
            clock: Arc::new(FixedClock),
            observer,
            providers,
            local_agent: agent(AGENT),
            backups_dir: dir.path().join("backups"),
        },
        similarity,
    );
    Fixture { _dir: dir, state }
}

fn default_fixture() -> Fixture {
    compose_fixture(Some(Arc::new(LocalHashSimilarity::new())))
}

fn seed_local(fixture: &Fixture, id: &str, content: &str) {
    fixture
        .state
        .write_record(record(id, content, AGENT, Scope::Global))
        .expect("seed write succeeds");
}

fn seed_scoped(fixture: &Fixture, id: &str, content: &str, owner: &str, scope: Scope) {
    let record = record(id, content, owner, scope);
    if owner == AGENT {
        fixture
            .state
            .write_record(record)
            .expect("seed write succeeds");
    } else {
        fixture
            .state
            .engine()
            .write(&agent(owner), record)
            .expect("seed write succeeds");
    }
}

#[test]
fn expanded_keyword_scope_cannot_grant_access_to_another_agent() {
    let fixture = default_fixture();
    let foreign = Scope::Private(agent("other"));
    seed_scoped(
        &fixture,
        "foreign",
        "cache server",
        "other",
        foreign.clone(),
    );
    for scope in [None, Some(&foreign)] {
        let result = fixture
            .state
            .search_expanded("cache server", 1, scope)
            .unwrap();
        assert!(result.results.is_empty());
        assert!(result.explanations.is_empty());
    }
}

#[test]
fn related_search_skips_quarantined_targets_and_neighbours() {
    let fixture = default_fixture();
    let mut row = record("parked", "cache server", AGENT, Scope::Global);
    row.status = rhizoma_domain::MemoryStatus::Quarantined;
    fixture.state.write_record(row).unwrap();
    seed_local(&fixture, "visible", "cache server notes");
    let matches = fixture
        .state
        .find_related(&related_request("self", Some("cache server"), 5))
        .unwrap();
    assert_eq!(matches.rows.len(), 1);
    assert_eq!(matches.rows[0].id, mem_id("visible"));
    let hidden = fixture
        .state
        .find_related(&related_request("parked", None, 5))
        .unwrap();
    assert!(hidden.rows.is_empty());
    let explicit = fixture
        .state
        .find_related(&related_request("parked", Some("cache server"), 5))
        .unwrap();
    assert!(explicit.rows.is_empty());
}

struct FailingPort;

impl SimilarityPort for FailingPort {
    fn neighbourhood(
        &self,
        _target: &str,
        _corpus: &[NeighbourCandidate],
        _exclude: Option<&MemoryId>,
        _top_k: usize,
    ) -> Result<Vec<NeighbourScore>, RelatedDegradedReason> {
        Err(RelatedDegradedReason::ProviderError)
    }
}

fn related_request(obs_id: &str, content: Option<&str>, top_k: usize) -> FindRelatedRequest {
    FindRelatedRequest {
        obs_id: obs_id.to_string(),
        content: content.map(str::to_string),
        corpus: None,
        top_k,
        scope: None,
    }
}

// --- find_related: frozen rows, deterministic ordering --------------------------

#[test]
fn find_related_returns_frozen_rows_ordered_by_similarity_descending() {
    let fixture = default_fixture();
    seed_local(&fixture, "self", "git worktree isolation notes");
    seed_local(&fixture, "n-a", "worktree dataset isolation");
    seed_local(&fixture, "n-b", "worktree unrelated jargon");
    seed_local(&fixture, "n-c", "cooking recipe notes");

    let result = fixture
        .state
        .find_related(&related_request("self", None, 2))
        .expect("find_related answers");
    assert_eq!(result.degraded_reason, None);
    let ids: Vec<&str> = result.rows.iter().map(|row| row.id.as_str()).collect();
    assert_eq!(
        ids,
        vec!["n-a", "n-b"],
        "self excluded, similarity descending"
    );
    let first = result.rows[0].similarity;
    let second = result.rows[1].similarity;
    assert!(
        first > second && second > 0.0,
        "expected descending similarities, got {first} then {second}"
    );
    assert_eq!(result.rows[0].title, "worktree dataset isolation");

    // The frozen four keys, and nothing else, on the JSON shape.
    let payload = result.rows_json();
    let rows = payload.as_array().expect("rows array");
    assert_eq!(rows.len(), 2);
    for row in rows {
        let mut keys: Vec<&str> = row
            .as_object()
            .expect("row")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec!["content", "id", "similarity", "title"],
            "row: {row}"
        );
    }
    assert_eq!(rows[0]["id"], "n-a");
    assert_eq!(rows[0]["content"], "worktree dataset isolation");

    // Deterministic ordering: a reversed caller corpus produces the same order.
    let mut reversed = related_request("self", Some("git worktree isolation notes"), 2);
    reversed.corpus = Some(vec![
        CandidateRow {
            id: mem_id("n-c"),
            title: "c".into(),
            content: "cooking recipe notes".into(),
        },
        CandidateRow {
            id: mem_id("n-b"),
            title: "b".into(),
            content: "worktree unrelated jargon".into(),
        },
        CandidateRow {
            id: mem_id("n-a"),
            title: "a".into(),
            content: "worktree dataset isolation".into(),
        },
        CandidateRow {
            id: mem_id("self"),
            title: "self".into(),
            content: "git worktree isolation notes".into(),
        },
    ]);
    let again = fixture
        .state
        .find_related(&reversed)
        .expect("find_related answers");
    let again_ids: Vec<&str> = again.rows.iter().map(|row| row.id.as_str()).collect();
    assert_eq!(again_ids, vec!["n-a", "n-b"]);
    assert_eq!(again.rows[0].similarity, first);

    // Read-only: the store fingerprint did not move.
    let stats = fixture.state.stats().expect("stats");
    assert_eq!(stats["rows"], 4);
}

// --- find_related: every closed degraded reason ---------------------------------

#[test]
fn find_related_reports_every_closed_degraded_reason() {
    let names: Vec<&str> = RelatedDegradedReason::ALL
        .iter()
        .map(|reason| reason.as_str())
        .collect();
    assert_eq!(
        names,
        vec![
            "content_unresolved",
            "keyword_provider",
            "no_candidates",
            "no_corpus_content",
            "empty_target_embedding",
            "empty_corpus_embedding",
            "only_self",
            "provider_error",
            "top_k_zero",
        ]
    );
    for reason in RelatedDegradedReason::ALL {
        let serialized = serde_json::to_value(reason).expect("serializes");
        assert_eq!(serialized, json!(reason.as_str()));
    }

    let fixture = default_fixture();
    seed_local(&fixture, "self", "git worktree isolation notes");

    let expect = |request: FindRelatedRequest, reason: RelatedDegradedReason| {
        let result = fixture.state.find_related(&request).expect("answers");
        assert!(
            result.rows.is_empty(),
            "rows must be empty: {:?}",
            result.rows
        );
        assert_eq!(result.degraded_reason, Some(reason));
        assert_eq!(result.rows_json(), json!([]));
    };

    // top_k_zero: an explicit zero width.
    expect(
        related_request("self", None, 0),
        RelatedDegradedReason::TopKZero,
    );
    // content_unresolved: an unknown observation with nothing supplied.
    expect(
        related_request("missing", None, 5),
        RelatedDegradedReason::ContentUnresolved,
    );
    // no_corpus_content: every candidate row carries empty content.
    expect(
        FindRelatedRequest {
            obs_id: "self".to_string(),
            content: Some("git worktree isolation notes".to_string()),
            corpus: Some(vec![CandidateRow {
                id: mem_id("empty"),
                title: String::new(),
                content: String::new(),
            }]),
            top_k: 5,
            scope: None,
        },
        RelatedDegradedReason::NoCorpusContent,
    );
    // empty_target_embedding: empty target text has no embedding.
    expect(
        FindRelatedRequest {
            obs_id: "self".to_string(),
            content: Some(String::new()),
            corpus: Some(vec![CandidateRow {
                id: mem_id("n-a"),
                title: "a".into(),
                content: "worktree isolation".into(),
            }]),
            top_k: 5,
            scope: None,
        },
        RelatedDegradedReason::EmptyTargetEmbedding,
    );
    // empty_corpus_embedding: tokenless corpus text embeds to nothing.
    expect(
        FindRelatedRequest {
            obs_id: "self".to_string(),
            content: Some("git worktree isolation notes".to_string()),
            corpus: Some(vec![CandidateRow {
                id: mem_id("blank"),
                title: "blank".into(),
                content: "   ".into(),
            }]),
            top_k: 5,
            scope: None,
        },
        RelatedDegradedReason::EmptyCorpusEmbedding,
    );
    // only_self: every candidate is the observation itself.
    expect(
        FindRelatedRequest {
            obs_id: "self".to_string(),
            content: None,
            corpus: Some(vec![CandidateRow {
                id: mem_id("self"),
                title: "self".into(),
                content: "git worktree isolation notes".into(),
            }]),
            top_k: 5,
            scope: None,
        },
        RelatedDegradedReason::OnlySelf,
    );

    // no_candidates: an empty canonical store and no caller corpus.
    let empty = default_fixture();
    let result = empty
        .state
        .find_related(&related_request(
            "self",
            Some("git worktree isolation notes"),
            5,
        ))
        .expect("answers");
    assert!(result.rows.is_empty());
    assert_eq!(
        result.degraded_reason,
        Some(RelatedDegradedReason::NoCandidates)
    );

    // keyword_provider: a composition without a similarity port.
    let keyword_only = compose_fixture(None);
    seed_local(&keyword_only, "self", "git worktree isolation notes");
    let result = keyword_only
        .state
        .find_related(&related_request("self", None, 5))
        .expect("answers");
    assert!(result.rows.is_empty());
    assert_eq!(
        result.degraded_reason,
        Some(RelatedDegradedReason::KeywordProvider)
    );

    // provider_error: a failing injected port.
    let failing = compose_fixture(Some(Arc::new(FailingPort)));
    seed_local(&failing, "self", "git worktree isolation notes");
    let result = failing
        .state
        .find_related(&related_request("self", None, 5))
        .expect("answers");
    assert!(result.rows.is_empty());
    assert_eq!(
        result.degraded_reason,
        Some(RelatedDegradedReason::ProviderError)
    );
}

// --- scope filter: honest domain Scope and agent identity -----------------------

fn parse_scope(tool: &str, value: Value) -> Result<Option<ScopeFilter>, ServerError> {
    ScopeFilter::parse(tool, &agent(AGENT), Some(&value))
}

#[test]
fn find_related_scope_filter_narrows_and_denies_foreign_scopes() {
    let fixture = default_fixture();
    seed_scoped(
        &fixture,
        "g",
        "deployment runbook shared notes",
        AGENT,
        Scope::Global,
    );
    seed_scoped(
        &fixture,
        "p-local",
        "deployment runbook private notes",
        AGENT,
        Scope::Private(agent(AGENT)),
    );
    seed_scoped(
        &fixture,
        "s-local",
        "deployment runbook shared notes",
        AGENT,
        Scope::shared(vec![agent(AGENT), agent("other")]).expect("shared scope"),
    );
    seed_scoped(
        &fixture,
        "p-foreign",
        "deployment runbook foreign notes",
        "intruder",
        Scope::Private(agent("intruder")),
    );

    let ids_for = |scope: Option<ScopeFilter>| -> Vec<String> {
        let mut request = related_request("self", Some("deployment runbook notes"), 10);
        request.scope = scope;
        let mut ids: Vec<String> = fixture
            .state
            .find_related(&request)
            .expect("answers")
            .rows
            .into_iter()
            .map(|row| row.id.as_str().to_string())
            .collect();
        ids.sort();
        ids
    };

    // No filter: the canonical pool is the records the local agent may read.
    assert_eq!(ids_for(None), vec!["g", "p-local", "s-local"]);

    // agent identity filter: readable records only, never a foreign scope.
    let agent_filter = parse_scope("find_related", json!({"agent": "local"}))
        .expect("valid filter")
        .expect("some filter");
    assert_eq!(ids_for(Some(agent_filter)), vec!["g", "p-local", "s-local"]);

    let global_only = parse_scope("find_related", json!({"scope": "global"}))
        .expect("valid filter")
        .expect("some filter");
    assert_eq!(ids_for(Some(global_only)), vec!["g"]);

    let private_only = parse_scope("find_related", json!({"scope": {"private": "local"}}))
        .expect("valid filter")
        .expect("some filter");
    assert_eq!(ids_for(Some(private_only)), vec!["p-local"]);

    // A foreign private scope is denied, never widened.
    let denied = parse_scope("find_related", json!({"scope": {"private": "intruder"}}));
    let error = denied.expect_err("foreign private scope is denied");
    assert!(matches!(error, ServerError::Forbidden(_)), "{error}");
    assert!(error.to_string().contains("scope denied"), "{error}");

    let denied = parse_scope("find_related", json!({"agent": "intruder"}));
    let error = denied.expect_err("foreign agent identity is denied");
    assert!(matches!(error, ServerError::Forbidden(_)), "{error}");
    assert!(error.to_string().contains("scope denied"), "{error}");

    let denied = parse_scope("find_related", json!({"scope": {"shared": ["intruder"]}}));
    let error = denied.expect_err("foreign shared scope is denied");
    assert!(matches!(error, ServerError::Forbidden(_)), "{error}");
    assert!(error.to_string().contains("scope denied"), "{error}");

    // Unusable filters are refused with an audited message, never widened.
    for invalid in [
        json!({"kind": "agent"}),
        json!({"scope": "banana"}),
        json!({"scope": {"private": ""}}),
        json!("local"),
        json!({"agent": 5}),
    ] {
        let error =
            parse_scope("find_related", invalid.clone()).expect_err("invalid filter is refused");
        assert!(
            matches!(error, ServerError::BadRequest(_)),
            "{invalid}: {error}"
        );
        assert!(error.to_string().contains("scope"), "{invalid}: {error}");
    }

    // Caller rows whose canonical scope cannot be verified never pass a filter.
    let filter = parse_scope("find_related", json!({"agent": "local"})).expect("valid filter");
    let request = FindRelatedRequest {
        obs_id: "self".to_string(),
        content: Some("deployment runbook notes".to_string()),
        corpus: Some(vec![CandidateRow {
            id: mem_id("ghost"),
            title: "ghost".into(),
            content: "deployment runbook notes".into(),
        }]),
        top_k: 5,
        scope: filter,
    };
    let result = fixture.state.find_related(&request).expect("answers");
    assert!(result.rows.is_empty());
    assert_eq!(
        result.degraded_reason,
        Some(RelatedDegradedReason::NoCandidates)
    );
}

// --- smart_search: caller pool and scope filter ---------------------------------

#[test]
fn caller_pool_parsing_is_validated_and_absent_empty_means_no_pool() {
    assert_eq!(
        parse_candidate_rows("t", "keyword_results", None).expect("absent"),
        None
    );
    assert_eq!(
        parse_candidate_rows("t", "keyword_results", Some(&json!(null))).expect("null"),
        None
    );
    assert_eq!(
        parse_candidate_rows("t", "keyword_results", Some(&json!([]))).expect("empty"),
        None
    );
    let rows = parse_candidate_rows(
        "smart_search",
        "keyword_results",
        Some(&json!([
            {"id": "row-a", "title": "A", "content": "deployment runbook"},
            {"id": 7, "content": "deployment backup"}
        ])),
    )
    .expect("valid pool")
    .expect("some rows");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].id.as_str(), "row-a");
    assert_eq!(rows[0].title, "A");
    assert_eq!(rows[1].id.as_str(), "7");
    assert_eq!(rows[1].title, "");

    let not_array = parse_candidate_rows("smart_search", "keyword_results", Some(&json!("x")))
        .expect_err("non-array refused");
    assert!(not_array.to_string().contains("keyword_results"));
    for invalid in [
        json!([{"content": "no id"}]),
        json!([{"id": "", "content": "blank id"}]),
        json!([{"id": "r", "content": 5}]),
        json!([{"id": true, "content": "bool id"}]),
        json!(["not-an-object"]),
    ] {
        let error = parse_candidate_rows("smart_search", "keyword_results", Some(&invalid))
            .expect_err("invalid row refused");
        let message = error.to_string();
        assert!(message.contains("keyword_results"), "{invalid}: {message}");
        assert!(message.contains("position 0"), "{invalid}: {message}");
    }
}

#[test]
fn smart_search_uses_the_caller_pool_and_honours_the_scope_filter() {
    let fixture = default_fixture();
    seed_scoped(
        &fixture,
        "rec-global",
        "deployment runbook global",
        AGENT,
        Scope::Global,
    );
    seed_scoped(
        &fixture,
        "rec-private",
        "deployment runbook private",
        AGENT,
        Scope::Private(agent(AGENT)),
    );
    seed_scoped(
        &fixture,
        "rec-foreign",
        "deployment runbook foreign",
        "intruder",
        Scope::Private(agent("intruder")),
    );

    // Absent pool and scope: the existing store path answers.
    let baseline = fixture
        .state
        .search("deployment runbook", 5)
        .expect("search answers");
    let unfiltered = fixture
        .state
        .search_with("deployment runbook", 5, None, None)
        .expect("search answers");
    assert_eq!(baseline, unfiltered);

    // Caller-supplied pool is used instead of the store pool.
    let pool = parse_candidate_rows(
        "smart_search",
        "keyword_results",
        Some(&json!([
            {"id": "caller-a", "title": "caller a",
             "content": "deployment runbook caller copy"}
        ])),
    )
    .expect("parses")
    .expect("rows");
    let result = fixture
        .state
        .search_with("deployment runbook", 5, Some(&pool), None)
        .expect("search answers");
    let ids: Vec<&str> = result.results.iter().map(|hit| hit.id.as_str()).collect();
    assert_eq!(ids, vec!["caller-a"]);
    assert_eq!(result.results[0].title, "caller a");

    // An empty pool keeps the store path byte for byte.
    let empty_pool = fixture
        .state
        .search_with("deployment runbook", 5, Some(&[]), None)
        .expect("search answers");
    assert_eq!(empty_pool, baseline);

    // Scope filter narrows the candidate pool before ranking.
    let readable = parse_scope("smart_search", json!({"agent": "local"})).expect("valid filter");
    let scoped = fixture
        .state
        .search_with("deployment runbook", 5, None, readable.as_ref())
        .expect("search answers");
    let mut scoped_ids: Vec<&str> = scoped.results.iter().map(|hit| hit.id.as_str()).collect();
    scoped_ids.sort_unstable();
    assert_eq!(scoped_ids, vec!["rec-global", "rec-private"]);

    let global_only =
        parse_scope("smart_search", json!({"scope": "global"})).expect("valid filter");
    let global_result = fixture
        .state
        .search_with("deployment runbook", 5, None, global_only.as_ref())
        .expect("search answers");
    let global_ids: Vec<&str> = global_result
        .results
        .iter()
        .map(|hit| hit.id.as_str())
        .collect();
    assert_eq!(global_ids, vec!["rec-global"]);

    // The caller pool is also filtered by the scope it can verify.
    let pool = parse_candidate_rows(
        "smart_search",
        "keyword_results",
        Some(&json!([
            {"id": "rec-global", "title": "global",
             "content": "deployment runbook global"},
            {"id": "rec-private", "title": "private",
             "content": "deployment runbook private"},
            {"id": "ghost", "title": "ghost",
             "content": "deployment runbook ghost"}
        ])),
    )
    .expect("parses")
    .expect("rows");
    let filtered = fixture
        .state
        .search_with("deployment runbook", 5, Some(&pool), global_only.as_ref())
        .expect("search answers");
    let filtered_ids: Vec<&str> = filtered.results.iter().map(|hit| hit.id.as_str()).collect();
    assert_eq!(filtered_ids, vec!["rec-global"]);

    // A scope the acting agent cannot read is refused before any read.
    let denied = parse_scope("smart_search", json!({"scope": {"private": "intruder"}}));
    let error = denied.expect_err("scope denied");
    assert!(matches!(error, ServerError::Forbidden(_)), "{error}");
    assert!(error.to_string().contains("scope denied"), "{error}");
}
