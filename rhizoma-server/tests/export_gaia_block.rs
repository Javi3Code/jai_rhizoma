//! Export gaia block contract (G7, spec S3): the additive top-level `gaia`
//! block of the `rhizoma-view/1` export document.
//!
//! The block is a read-only snapshot of the caretaker's own state (the
//! `StatusReport` fields `last_run`, `counters`, `audit`, `quarantine`,
//! `cursor`, `footprint` plus a bounded action timeline from the trace), or
//! the honest unavailability when no caretaker is configured or it has never
//! run. The export never fails on gaia, never mutates the store and never
//! creates caretaker state; the schema id stays `rhizoma-view/1` and a
//! document without the block still validates.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use common::{AGENT, agent, episodic};
use rhizoma_domain::{Clock, Scope, Timestamp};
use rhizoma_server::studio::{LEGACY_VIEW_SCHEMA_ID, VIEW_SCHEMA_ID, validate_view_document};
use rhizoma_server::{
    AppState, GAIA_STATE_MISSING_REASON, GAIA_UNAVAILABLE_REASON, GaiaSettings, ServerConfig,
};
use serde_json::{Value, json};
use tempfile::TempDir;

const NOW_MS: i64 = 1_735_689_600_000; // 2025-01-01T00:00:00Z
/// The documented bound of the export's action timeline (the trace readout
/// limit the server already enforces).
const TIMELINE_BOUND: usize = 200;

/// A deterministic advancing clock: every read moves the instant one second
/// forward, so append-only version writes always land on a fresh record time.
struct StepClock {
    next: AtomicI64,
}

impl StepClock {
    fn new(start: i64) -> Self {
        Self {
            next: AtomicI64::new(start),
        }
    }
}

impl Clock for StepClock {
    fn now(&self) -> Timestamp {
        let millis = self.next.fetch_add(1_000, Ordering::SeqCst);
        Timestamp::from_millis(millis).expect("valid timestamp")
    }
}

struct ExportHarness {
    dir: TempDir,
    gaia_dir: PathBuf,
    state: Arc<AppState>,
}

impl ExportHarness {
    fn start(gaia: GaiaSettings) -> Self {
        let dir = tempfile::tempdir().expect("temp dir");
        let store_path = dir.path().join("store.sqlite3");
        let gaia_dir = dir.path().join("gaia");
        let mut gaia = gaia;
        if gaia.state_dir.is_none() && gaia.is_configured() {
            gaia = gaia.with_state_dir(gaia_dir.clone());
        }
        let config = ServerConfig::new(store_path)
            .with_gaia(gaia)
            .with_clock(Arc::new(StepClock::new(NOW_MS)));
        let state = AppState::open(&config).expect("state opens");
        Self {
            dir,
            gaia_dir,
            state,
        }
    }

    fn configured() -> Self {
        Self::start(GaiaSettings::default().with_enabled(true))
    }

    fn unconfigured() -> Self {
        Self::start(GaiaSettings::default())
    }

    fn seed(&self) {
        let record = episodic(
            "rec-a",
            "el usuario configura el proyecto rhizoma en el servidor local",
            AGENT,
            Scope::Private(agent(AGENT)),
            NOW_MS,
        );
        self.state
            .write_record(record)
            .expect("seed write succeeds");
    }
}

/// Every file under `root` (recursively) as `(relative path, bytes)`, sorted.
fn snapshot(root: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("read dir") {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let bytes = fs::read(&path).expect("read file");
                let name = path
                    .strip_prefix(root)
                    .expect("under root")
                    .display()
                    .to_string();
                files.push((name, bytes));
            }
        }
    }
    files.sort();
    files
}

#[test]
fn export_carries_the_gaia_block_when_the_caretaker_is_configured_and_has_run() {
    let harness = ExportHarness::configured();
    harness.seed();
    harness.state.gaia_provision().expect("provision");
    harness.state.gaia_run().expect("run");

    let document = harness.state.export_view().expect("export succeeds");
    assert_eq!(document["schema"], VIEW_SCHEMA_ID);
    assert!(document["nodes"].is_array());
    assert!(document["edges"].is_array());

    let gaia = &document["gaia"];
    assert_eq!(gaia["available"], json!(true), "gaia block: {gaia}");
    assert!(
        gaia["last_run"].is_object(),
        "the block carries the last run: {gaia}"
    );
    assert!(gaia["counters"].is_object());
    assert!(gaia["audit"].is_object());
    assert!(gaia["quarantine"].is_object());
    assert!(gaia["cursor"].is_object());
    assert!(gaia["footprint"].is_object());

    let timeline = &gaia["timeline"];
    let entries = timeline["entries"].as_array().expect("timeline entries");
    assert!(
        !entries.is_empty(),
        "the run left an action in the trace: {timeline}"
    );
    assert_eq!(timeline["count"], json!(entries.len()));
    assert!(timeline["total_recorded"].as_u64().expect("total") >= entries.len() as u64);

    assert_eq!(validate_view_document(&document), Ok(()));
}

#[test]
fn export_reports_the_honest_unavailability_when_gaia_is_unconfigured() {
    let harness = ExportHarness::unconfigured();
    let document = harness.state.export_view().expect("export succeeds");
    let gaia = &document["gaia"];
    assert_eq!(gaia["available"], json!(false), "gaia block: {gaia}");
    assert_eq!(gaia["reason"], json!(GAIA_UNAVAILABLE_REASON));
    assert_eq!(validate_view_document(&document), Ok(()));
}

#[test]
fn export_reports_the_missing_state_reason_and_creates_nothing_when_gaia_never_ran() {
    let harness = ExportHarness::configured();
    let document = harness.state.export_view().expect("export succeeds");
    let gaia = &document["gaia"];
    assert_eq!(gaia["available"], json!(false), "gaia block: {gaia}");
    assert_eq!(gaia["reason"], json!(GAIA_STATE_MISSING_REASON));
    assert!(
        !harness.gaia_dir.exists(),
        "the export never creates the caretaker state directory"
    );
    assert_eq!(validate_view_document(&document), Ok(()));
}

#[test]
fn export_never_mutates_the_store_or_the_gaia_state() {
    let harness = ExportHarness::configured();
    harness.seed();
    harness.state.gaia_provision().expect("provision");
    harness.state.gaia_run().expect("run");

    let store_path = harness.dir.path().join("store.sqlite3");
    let before_store = fs::read(&store_path).expect("store bytes");
    let before_gaia = snapshot(&harness.gaia_dir);

    let first = harness.state.export_view().expect("export succeeds");
    let second = harness.state.export_view().expect("export succeeds");
    assert_eq!(first, second, "the export is deterministic");

    assert_eq!(
        fs::read(&store_path).expect("store bytes"),
        before_store,
        "the export never mutates the store"
    );
    assert_eq!(
        snapshot(&harness.gaia_dir),
        before_gaia,
        "the export never mutates the caretaker state"
    );
}

#[test]
fn export_gaia_block_caps_the_timeline_at_the_documented_bound() {
    let harness = ExportHarness::configured();
    fs::create_dir_all(&harness.gaia_dir).expect("gaia dir");
    let total = TIMELINE_BOUND + 50;
    let mut trace = String::new();
    for index in 0..total {
        let action = json!({
            "ts": NOW_MS + i64::try_from(index).expect("fits") * 1_000,
            "run_id": format!("run-{index:04}"),
            "op": "review",
            "outcome": "reviewed",
        });
        trace.push_str(&action.to_string());
        trace.push('\n');
    }
    fs::write(harness.gaia_dir.join("trace.jsonl"), trace).expect("trace file");

    let document = harness.state.export_view().expect("export succeeds");
    let timeline = &document["gaia"]["timeline"];
    let entries = timeline["entries"].as_array().expect("entries");
    assert_eq!(
        entries.len(),
        TIMELINE_BOUND,
        "the timeline stays bounded: {timeline}"
    );
    assert_eq!(timeline["total_recorded"], json!(total));
    assert_eq!(
        entries[0]["run_id"],
        json!("run-0050"),
        "the timeline keeps the last actions"
    );
    assert_eq!(
        entries[TIMELINE_BOUND - 1]["run_id"],
        json!(format!("run-{:04}", total - 1))
    );
    assert_eq!(validate_view_document(&document), Ok(()));
}

#[test]
fn schema_validation_passes_with_and_without_the_gaia_block() {
    let harness = ExportHarness::configured();
    let with_block = harness.state.export_view().expect("export succeeds");
    assert!(
        with_block.get("gaia").is_some(),
        "the configured export carries the block"
    );
    assert_eq!(validate_view_document(&with_block), Ok(()));

    let mut without_block = with_block.clone();
    without_block
        .as_object_mut()
        .expect("object")
        .remove("gaia");
    assert_eq!(
        validate_view_document(&without_block),
        Ok(()),
        "a document without the block still validates"
    );

    let mut legacy = without_block;
    legacy["schema"] = json!(LEGACY_VIEW_SCHEMA_ID);
    assert_eq!(
        validate_view_document(&legacy),
        Ok(()),
        "the legacy schema id stays readable with the block removed"
    );
}

/// The document shape the block must not disturb: the frozen export keys.
#[test]
fn export_keeps_the_frozen_keys_alongside_the_gaia_block() {
    let harness = ExportHarness::configured();
    let document: Value = harness.state.export_view().expect("export succeeds");
    let object = document.as_object().expect("object");
    assert!(object.contains_key("schema"));
    assert!(object.contains_key("nodes"));
    assert!(object.contains_key("edges"));
    assert_eq!(document["schema"], json!(VIEW_SCHEMA_ID));
}
