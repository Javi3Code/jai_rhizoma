//! Behavior tests for the deterministic layout cache (P11): positions are
//! computed once per `(corpus identity, layout)` and reused while the
//! corpus is unchanged; a cached position is byte-identical to a fresh
//! computation, so the cache never changes rendered output.

use rhizoma_view::layout::{
    LAYOUT_CACHE_MAX_ENTRIES, LayoutCache, LayoutMode, corpus_identity, layout_design,
};
use rhizoma_view::model::MemoryGraphModel;

const FIXTURE: &str = include_str!("../fixtures/sample-graph.json");

fn model() -> MemoryGraphModel {
    MemoryGraphModel::from_json_str(FIXTURE).expect("the seeded fixture validates")
}

fn model_from(json: &str) -> MemoryGraphModel {
    MemoryGraphModel::from_json_str(json).expect("inline graph validates")
}

/// The identity is stable for the same corpus (any input order) and moves
/// with every field the layouts read; a field they never read does not.
#[test]
fn corpus_identity_is_stable_and_sensitive() {
    let a = corpus_identity(&model());
    let b = corpus_identity(&model());
    assert_eq!(a, b, "same corpus → same identity");

    // Shuffled input order parses to the same canonical model → same id.
    let mut shuffled = serde_json::from_str::<serde_json::Value>(FIXTURE).unwrap();
    let mut rev: Vec<serde_json::Value> = shuffled["nodes"].as_array().unwrap().clone();
    rev.reverse();
    shuffled["nodes"] = serde_json::Value::Array(rev);
    assert_eq!(
        corpus_identity(&model_from(&shuffled.to_string())),
        a,
        "input order does not move the identity"
    );

    let base = r#"{"nodes":[{"id":"n","kind":"semantic","layer":"L2","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"}],"edges":[]}"#;
    let base_id = corpus_identity(&model_from(base));
    // Every layout-relevant field change moves the identity.
    for mutated in [
        base.replace(r#""id":"n""#, r#""id":"m""#),
        base.replace(r#""kind":"semantic""#, r#""kind":"episodic""#),
        base.replace(r#""layer":"L2""#, r#""layer":"L3""#),
        base.replace(r#""salience":0.5"#, r#""salience":0.6"#),
        base.replace(r#""created":"2026-01-01""#, r#""created":"2026-01-02""#),
    ] {
        assert_ne!(
            corpus_identity(&model_from(&mutated)),
            base_id,
            "mutation must change the identity: {mutated}"
        );
    }
    // A field the layouts never read does not move the identity.
    let same = base.replace(r#""title":"t""#, r#""title":"other""#);
    assert_eq!(
        corpus_identity(&model_from(&same)),
        base_id,
        "a non-layout field must not move the identity"
    );
}

/// An unchanged corpus reuses the computed positions; a new layout mode or
/// a changed corpus misses again.
#[test]
fn layout_cache_reuses_positions_while_the_corpus_is_unchanged() {
    let mut cache = LayoutCache::new();
    let m = model();
    let first = cache.design(&m, LayoutMode::LayerColumns).clone();
    assert_eq!(
        (cache.misses(), cache.hits()),
        (1, 0),
        "first call computes"
    );
    let again = cache.design(&m, LayoutMode::LayerColumns).clone();
    assert_eq!((cache.misses(), cache.hits()), (1, 1), "second call reuses");
    assert_eq!(first, again, "the reused positions are identical");

    // A different layout mode is a different entry.
    let radial = cache.design(&m, LayoutMode::RadialRings).clone();
    assert_eq!((cache.misses(), cache.hits()), (2, 1));
    assert_ne!(first, radial);

    // A changed corpus misses again.
    let mutated = model_from(
        r#"{"nodes":[{"id":"n","kind":"semantic","layer":"L2","state":"current","title":"t","content":"c","salience":0.6,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"}],"edges":[]}"#,
    );
    let _ = cache.design(&mutated, LayoutMode::LayerColumns);
    assert_eq!((cache.misses(), cache.hits()), (3, 1));
}

/// A cached position is byte-identical to a fresh computation for every
/// layout mode — the cache never changes rendered output.
#[test]
fn cached_positions_are_byte_identical_to_fresh_computation() {
    let mut cache = LayoutCache::new();
    let m = model();
    for mode in [
        LayoutMode::LayerColumns,
        LayoutMode::RadialRings,
        LayoutMode::SwimlaneTime,
    ] {
        assert_eq!(
            cache.design(&m, mode),
            &layout_design(&m, mode),
            "mode {mode:?}: cached positions differ from a fresh layout"
        );
        // The second call (a cache hit) returns the same bytes.
        assert_eq!(
            cache.design(&m, mode),
            &layout_design(&m, mode),
            "mode {mode:?}: cached hit differs from a fresh layout"
        );
    }
}

/// The cache is bounded: distinct corpora beyond the cap start it over,
/// so a long-lived view cannot grow it without limit.
#[test]
fn layout_cache_is_bounded() {
    let mut cache = LayoutCache::new();
    for i in 0..(LAYOUT_CACHE_MAX_ENTRIES + 4) {
        let doc = format!(
            r#"{{"nodes":[{{"id":"n{i}","kind":"semantic","layer":"L0","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"}}],"edges":[]}}"#
        );
        let m = model_from(&doc);
        let _ = cache.design(&m, LayoutMode::LayerColumns);
    }
    assert!(
        cache.len() <= LAYOUT_CACHE_MAX_ENTRIES,
        "cache grew past the cap: {}",
        cache.len()
    );
}
