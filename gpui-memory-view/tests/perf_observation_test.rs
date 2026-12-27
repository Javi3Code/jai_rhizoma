//! G6 performance observations — **own scenario, labelled** (not an
//! official benchmark). These record placement, search and per-frame
//! computation cost for a deterministic synthetic corpus and, when
//! present, the real 935-node export.
//!
//! Run with:
//! ```text
//! cargo test --offline --release --test perf_observation_test -- --ignored --nocapture
//! ```
//!
//! The real export path is `/tmp/rhiz-view.json` (produced by
//! `rhiz export-view`); the synthetic corpora are generated here so the
//! observation is reproducible without the store.

use std::time::{Duration, Instant};

use rhizoma_view::layout::{self, LayoutMode, Viewport};
use rhizoma_view::model::MemoryGraphModel;
use rhizoma_view::state::ViewSession;

const REAL_EXPORT: &str = "/tmp/rhiz-view.json";

/// A deterministic synthetic corpus of `n` nodes. Instants are epoch
/// milliseconds spread over ~2 years (the store's native unit, G1);
/// kinds/layers/states cycle so the layouts and clusters have real
/// structure. No edges — matching the real export's point cloud (G4).
fn synthetic_corpus(n: usize) -> String {
    let kinds = ["semantic", "episodic", "procedural", "relational"];
    let layers = ["L0", "L1", "L2", "L3", "L4", "L5"];
    let states = ["current", "superseded", "flagged"];
    // 2025-01-01T00:00:00Z in epoch ms, spread over ~2 years.
    let base_ms: i64 = 1_735_689_600_000;
    let span_ms: i64 = 63_072_000_000; // ~2 years

    let mut nodes = String::new();
    nodes.push('[');
    for i in 0..n {
        if i > 0 {
            nodes.push(',');
        }
        let created = base_ms + (i as i64 * span_ms) / n as i64;
        let salience = ((i * 37) % 100) as f32 / 100.0;
        let valence = ((i * 53) % 200) as f32 / 100.0 - 1.0;
        let confidence = ((i * 29) % 100) as f32 / 100.0;
        let kind = kinds[i % kinds.len()];
        let layer = layers[i % layers.len()];
        let state = states[i % states.len()];
        let m = i % 7;
        nodes.push_str(&format!(
            r#"{{"id":"syn_{i:05}","kind":"{kind}","layer":"{layer}","state":"{state}","title":"synthetic record {i}","content":"**What**: synthetic observation {i}. **Why**: perf observation. **Learned**:\n- deterministic corpus entry `syn_{i:05}`.","salience":{salience:.2},"valence":{valence:.2},"confidence":{confidence:.2},"valid_from":{created},"created":{created},"tags":["synthetic","perf-{m}"]}}"#
        ));
    }
    nodes.push(']');
    format!(r#"{{"schema":"rhizoma-view/1","nodes":{nodes},"edges":[]}}"#)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// Parse + placement + search + per-frame computation for one corpus.
fn observe(label: &str, json: &str) {
    let n_nodes = json.matches("\"id\":").count();

    // Parse (model validation + sorting + indexing).
    let t = Instant::now();
    let model = MemoryGraphModel::from_json_str(json).expect("corpus validates");
    let parse = t.elapsed();

    // Placement: full layout computation in each mode.
    let viewport = Viewport {
        width: 1440.0,
        height: 900.0,
    };
    let mut placement = String::new();
    for mode in [
        LayoutMode::LayerColumns,
        LayoutMode::RadialRings,
        LayoutMode::SwimlaneTime,
    ] {
        let t = Instant::now();
        let design = layout::layout_design(&model, mode);
        let _ = layout::fit_transform(mode, viewport);
        placement.push_str(&format!(
            "    {:?}: {:.2} ms ({} positions)\n",
            mode,
            ms(t.elapsed()),
            design.len()
        ));
    }

    // Search latency: a few representative queries over the corpus.
    let mut session = ViewSession::new(model.clone());
    let queries = ["", "syn_000", "semantic", "perf-3", "zzz-no-match"];
    let mut search = String::new();
    for q in queries {
        let t = Instant::now();
        session.set_query(if q.is_empty() {
            None
        } else {
            Some(q.to_string())
        });
        let visible = session.visible_nodes().len();
        search.push_str(&format!(
            "    query {q:?}: {:.3} ms → {visible} visible\n",
            ms(t.elapsed())
        ));
    }
    session.set_query(None);

    // Per-frame computation proxy (cluster mode, no edges): visible
    // nodes + cluster aggregation. The paint itself needs a window and
    // is not measured here.
    let visible = session.visible_nodes();
    let t = Instant::now();
    let _ = session.visible_nodes();
    let clusters = rhizoma_view::cluster::clusters(&visible);
    let frame = t.elapsed();

    println!(
        "\n=== {label} ({n_nodes} nodes, 0 edges) ===\n  \
         parse:            {:.2} ms\n  \
         placement:\n{placement}\
         search latency:\n{search}\
         per-frame proxy (visible + clusters): {:.3} ms → {} clusters\n",
        ms(parse),
        ms(frame),
        clusters.len()
    );
}

/// The real 935-node export, when present, then the synthetic corpora.
#[test]
#[ignore]
fn perf_observation() {
    if let Ok(real) = std::fs::read_to_string(REAL_EXPORT) {
        observe("real export (rhiz export-view)", &real);
    } else {
        println!("\n[real export absent at {REAL_EXPORT} — synthetic only]");
    }
    observe("synthetic 935", &synthetic_corpus(935));
    observe("synthetic 10k", &synthetic_corpus(10_000));
}
