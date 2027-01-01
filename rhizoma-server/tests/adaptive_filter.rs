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
    composed_seeded(
        dir,
        settings,
        &[
            ("r1", "the cache server restarts after the upgrade"),
            ("r2", "graph database migration notes for the wiki"),
            ("r3", "cache warm upgrade restart notes for the server"),
        ],
    )
}

/// A keyword-floor state over a fresh temp store seeded with the given
/// `(id, content)` pairs, composed with the given settings and a fixed clock.
fn composed_seeded(
    dir: &TempDir,
    settings: RhizomaSettings,
    seeds: &[(&str, &str)],
) -> Arc<AppState> {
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
    for (id, content) in seeds {
        state.write_record(record(id, content)).expect("seed write");
    }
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
    // same request builder and keeps its frozen document shape. The shape
    // alone does not prove the stage ran on this path; the dedicated pin
    // below does (a deterministic fixture the adaptive threshold provably
    // changes), so this test keeps the shape check and the pin carries the
    // enforcement.
    let context = state
        .build_context("cache server restart", 200, 5)
        .expect("the context assembles");
    assert!(context.get("text").is_some());
    assert!(context.get("items").is_some());
}

/// The record ids packed by a context document, in packing order.
fn packed_ids(context: &serde_json::Value) -> Vec<String> {
    context["items"]
        .as_array()
        .expect("items is an array")
        .iter()
        .map(|item| {
            item["id"]
                .as_str()
                .expect("item id is a string")
                .to_string()
        })
        .collect()
}

#[test]
fn the_knob_on_context_path_provably_runs_the_adaptive_stage_and_changes_the_packed_context() {
    // The query "cache server restart" tokenises to {cache, server, restart}
    // and the keyword floor scores by overlap coefficient, so the fixture is
    // deterministic:
    //   "strong-a"  "cache server restart notes"   -> 3/3 = 1.0
    //   "strong-b"  "the cache server restart log" -> 3/3 = 1.0
    //   "weak"     "cache server notes"            -> 2/3
    // With the knob on, τ(q) = max(τ_min, μ_s − σ_s) over [1.0, 1.0, 2/3]
    // sits at ≈ 0.73, above the weak candidate's 2/3: the adaptive stage
    // provably drops it, so the packed context loses it. With the knob off
    // no stage runs and the weak candidate is packed. This assertion cannot
    // pass if the context path skips the adaptive stage: the same seeded
    // store and fixed clock would then pack the identical document in both
    // knobs, and the weak id would survive the knob-on context.
    let query = "cache server restart";
    let seeds = [
        ("strong-a", "cache server restart notes"),
        ("strong-b", "the cache server restart log"),
        ("weak", "cache server notes"),
    ];

    // Knob on: the stage runs behind the context search and drops the weak
    // candidate before packing.
    let dir_on = tempfile::tempdir().expect("temp dir");
    let state_on = composed_seeded(
        &dir_on,
        RhizomaSettings {
            adaptive_filter: true,
            ..RhizomaSettings::default()
        },
        &seeds,
    );
    let search_on = state_on
        .search_for_context(query, 5)
        .expect("the retrieval answers");
    let stage = search_on
        .plan_trace
        .stages
        .iter()
        .find(|stage| stage.stage == "adaptive")
        .expect("the adaptive stage runs behind the context search")
        .clone();
    assert!(stage.ran, "the adaptive stage ran, not skipped");
    assert_eq!(
        stage.candidates_in, 3,
        "all three matching candidates entered the stage"
    );
    assert_eq!(
        stage.candidates_out, 2,
        "the adaptive threshold provably dropped the weak candidate"
    );
    let context_on = state_on
        .build_context(query, 200, 5)
        .expect("the context assembles");
    let ids_on = packed_ids(&context_on);
    assert!(
        !ids_on.contains(&"weak".to_string()),
        "the packed context dropped the weak candidate the adaptive stage cut: {ids_on:?}"
    );
    assert!(
        ids_on.contains(&"strong-a".to_string()) && ids_on.contains(&"strong-b".to_string()),
        "the surviving candidates are packed: {ids_on:?}"
    );
    assert!(
        !context_on["text"]
            .as_str()
            .expect("text is a string")
            .contains("cache server notes"),
        "the packed text carries no trace of the dropped candidate"
    );

    // Knob off: the same store content packs the weak candidate, and no
    // adaptive stage exists in the trace.
    let dir_off = tempfile::tempdir().expect("temp dir");
    let state_off = composed_seeded(&dir_off, RhizomaSettings::default(), &seeds);
    let search_off = state_off
        .search_for_context(query, 5)
        .expect("the retrieval answers");
    assert!(
        search_off
            .plan_trace
            .stages
            .iter()
            .all(|stage| stage.stage != "adaptive"),
        "the default trace carries no adaptive stage"
    );
    let context_off = state_off
        .build_context(query, 200, 5)
        .expect("the context assembles");
    let ids_off = packed_ids(&context_off);
    assert!(
        ids_off.contains(&"weak".to_string()),
        "the default path packs every matching candidate: {ids_off:?}"
    );
    assert_ne!(
        ids_on, ids_off,
        "the knob-on and knob-off packed contexts differ: the difference is the adaptive stage's drop, so the stage provably ran on the context path"
    );
}
