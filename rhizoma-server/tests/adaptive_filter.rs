//! The `RHIZOMA_ADAPTIVE_FILTER` knob (M3, absorption-promotion-2027-01 T3):
//! the resolved settings carry the opt-in into the composition root and the
//! service layer attaches the adaptive filtering stage behind search only
//! when the knob is on. Default off keeps every default output untouched:
//! the search trace carries no adaptive stage and the context packet keeps
//! its frozen shape. Deterministic keyword floor only — no provider, no
//! network, no LLM.

use std::sync::Arc;

use rhizoma_domain::{
    AgentId, EpisodicBody, FixedClock, KindBody, MemoryId, MemoryKind, MemoryRecord,
    RhizomaSettings, Scope, SourceRef, Timestamp,
};
use rhizoma_observability::{InMemorySink, ObservabilityConfig, ObserverHandle};
use rhizoma_server::{AppParts, AppState, RetrievalProviders};
use rhizoma_storage::{Store, StoreConfig};
use tempfile::TempDir;

const AGENT: &str = "local";
const CREATED_MS: i64 = 1_600_000_000_000;

fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("valid agent id")
}

fn mem_id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid memory id")
}

fn record(id: &str, content: &str) -> MemoryRecord {
    let owner_id = agent(AGENT);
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
        Scope::Global,
        owner_id,
        SourceRef::new("test", None, None).expect("valid source"),
        Timestamp::from_millis(CREATED_MS).expect("valid timestamp"),
    )
    .expect("valid record")
}

/// A keyword-floor state over a fresh temp store with three seeded records,
/// composed with the given settings and a fixed clock.
fn composed(dir: &TempDir, settings: RhizomaSettings) -> Arc<AppState> {
    let store = Arc::new(
        Store::open(dir.path().join("store.sqlite3"), StoreConfig::default()).expect("store opens"),
    );
    let observer = ObserverHandle::from_sink(ObservabilityConfig::default(), InMemorySink::new(16))
        .expect("valid observer config");
    let state = AppState::compose(AppParts {
        store: Arc::clone(&store),
        settings,
        clock: Arc::new(FixedClock::new(
            Timestamp::from_millis(CREATED_MS).expect("valid timestamp"),
        )),
        observer,
        providers: RetrievalProviders::keyword_only(Arc::clone(&store)),
        local_agent: agent(AGENT),
        backups_dir: dir.path().join("backups"),
    });
    state
        .write_record(record("r1", "the cache server restarts after the upgrade"))
        .expect("seed write");
    state
        .write_record(record("r2", "graph database migration notes for the wiki"))
        .expect("seed write");
    state
        .write_record(record(
            "r3",
            "cache warm upgrade restart notes for the server",
        ))
        .expect("seed write");
    state
}

#[test]
fn the_knob_is_off_by_default_and_the_outputs_carry_no_adaptive_stage() {
    let dir = tempfile::tempdir().expect("temp dir");
    let state = composed(&dir, RhizomaSettings::default());

    // The search behind context carries no adaptive stage: the default path
    // is byte-identical to the pre-change behaviour.
    let search = state
        .search_for_context("cache server restart", 5)
        .expect("the retrieval answers");
    assert!(
        search
            .plan_trace
            .stages
            .iter()
            .all(|stage| stage.stage != "adaptive"),
        "the default trace carries no adaptive stage"
    );

    // The context packet keeps its frozen shape and is deterministic.
    let context = state
        .build_context("cache server restart", 200, 5)
        .expect("the context assembles");
    assert!(context.get("text").is_some());
    let again = state
        .build_context("cache server restart", 200, 5)
        .expect("the context assembles");
    assert_eq!(context, again, "the same request answers the same document");
}

#[test]
fn the_knob_on_attaches_the_adaptive_stage_behind_search() {
    let dir = tempfile::tempdir().expect("temp dir");
    let settings = RhizomaSettings {
        adaptive_filter: true,
        ..RhizomaSettings::default()
    };
    let state = composed(&dir, settings);

    let search = state
        .search_for_context("cache server restart", 5)
        .expect("the retrieval answers");
    let stage = search
        .plan_trace
        .stages
        .iter()
        .find(|stage| stage.stage == "adaptive")
        .expect("the adaptive stage runs behind search")
        .clone();
    assert!(stage.ran);

    // The context --max-tokens packing path reaches the stage through the
    // same request builder and keeps its frozen document shape.
    let context = state
        .build_context("cache server restart", 200, 5)
        .expect("the context assembles");
    assert!(context.get("text").is_some());
    assert!(context.get("items").is_some());
}
