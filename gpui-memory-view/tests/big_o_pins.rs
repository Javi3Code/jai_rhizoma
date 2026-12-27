//! Big-O pins for the per-frame hot paths (odd/tasks/big-o-o1-wave.md,
//! T3, S1–S2): a layout-cache hit must not recompute the corpus digest,
//! and repeated frames with the same visible set must reuse the cluster
//! result — with zero observable behavior change. Positions, cluster
//! assignments and draw order stay byte-identical to the uncached
//! computation (the layout cache's byte-identity pin is re-pinned here).

use std::rc::Rc;

use rhizoma_view::cluster::{CLUSTER_CACHE_MAX_ENTRIES, ClusterCache, clusters};
use rhizoma_view::layout::{LayoutCache, LayoutMode, layout_design};
use rhizoma_view::model::{Filter, Layer, MemoryGraphModel};

const FIXTURE: &str = include_str!("../fixtures/sample-graph.json");

fn model() -> MemoryGraphModel {
    MemoryGraphModel::from_json_str(FIXTURE).expect("the seeded fixture validates")
}

fn model_from(json: &str) -> MemoryGraphModel {
    MemoryGraphModel::from_json_str(json).expect("inline graph validates")
}

const BASE: &str = r#"{"nodes":[{"id":"n","kind":"semantic","layer":"L2","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"}],"edges":[]}"#;

/// (a) A cache hit on the same shared corpus returns byte-identical
/// positions and does not recompute the corpus digest: the digest runs
/// once per model object, and every repeated frame reuses it.
#[test]
fn layout_cache_hit_does_not_recompute_the_corpus_digest() {
    let mut cache = LayoutCache::new();
    let shared = Rc::new(model());

    let first = cache.design(&shared, LayoutMode::LayerColumns).clone();
    assert_eq!(
        (cache.misses(), cache.hits(), cache.digest_computations()),
        (1, 0, 1),
        "first call computes the layout and the digest once"
    );

    // Repeated frames: same corpus → byte-identical positions, no digest
    // recomputation, no new layout computation.
    for frame in 1..=10 {
        let again = cache.design(&shared, LayoutMode::LayerColumns);
        assert_eq!(again, &first, "the reused positions are identical");
        assert_eq!(
            (cache.misses(), cache.hits(), cache.digest_computations()),
            (1, frame, 1),
            "a hit must not recompute the digest or the layout"
        );
    }

    // The pin: cached positions are byte-identical to a fresh
    // computation, for every mode.
    for mode in [
        LayoutMode::LayerColumns,
        LayoutMode::RadialRings,
        LayoutMode::SwimlaneTime,
    ] {
        assert_eq!(
            cache.design(&shared, mode),
            &layout_design(&shared, mode),
            "mode {mode:?}: cached positions differ from a fresh layout"
        );
    }
}

/// A changed corpus on the shared path misses again: the O(1) identity
/// check never serves stale positions, and the original model still hits
/// its memo (the memo holds more than the most recent model).
#[test]
fn layout_cache_shared_path_misses_on_a_changed_corpus() {
    let mut cache = LayoutCache::new();
    let base = Rc::new(model_from(BASE));
    let mutated = Rc::new(model_from(
        &BASE.replace(r#""layer":"L2""#, r#""layer":"L3""#),
    ));

    let first = cache.design(&base, LayoutMode::LayerColumns).clone();
    let second = cache.design(&mutated, LayoutMode::LayerColumns).clone();
    assert_eq!(
        (cache.misses(), cache.hits(), cache.digest_computations()),
        (2, 0, 2),
        "a different model object recomputes the digest"
    );
    assert_ne!(first, second, "the mutation changes the positions");

    // The original model still hits its memo — no recompute.
    let again = cache.design(&base, LayoutMode::LayerColumns);
    assert_eq!(again, &first);
    assert_eq!(
        (cache.misses(), cache.hits(), cache.digest_computations()),
        (2, 1, 2)
    );
}

/// (b) Repeated frames with the same visible set return identical
/// clusters and reuse the cached result: the aggregation runs once per
/// (model, filter) pair, not once per frame.
#[test]
fn repeated_frames_with_the_same_visible_set_reuse_the_clusters() {
    let mut cache = ClusterCache::new();
    let shared = Rc::new(model());
    let filter = Filter::default();
    let visible = filter.visible_nodes(&shared);

    let first = cache.clusters_for(&shared, &filter, &visible).clone();
    assert_eq!(
        first,
        clusters(&visible),
        "identical to a fresh aggregation"
    );
    assert_eq!((cache.misses(), cache.hits()), (1, 0));

    for frame in 1..=10 {
        let again = cache.clusters_for(&shared, &filter, &visible);
        assert_eq!(again, &first, "the reused clusters are identical");
        assert_eq!(
            (cache.misses(), cache.hits()),
            (1, frame),
            "repeated frames must reuse the cached clusters"
        );
    }

    // A changed visible set (a filter toggle) is a new identity: it
    // recomputes, correctly, and the old entry stays cached.
    let mut narrowed = Filter::default();
    narrowed.toggle_layer(Layer::L2);
    let visible_l2 = narrowed.visible_nodes(&shared);
    let second = cache.clusters_for(&shared, &narrowed, &visible_l2).clone();
    assert_eq!(second, clusters(&visible_l2));
    assert_eq!((cache.misses(), cache.hits()), (2, 10));

    let again = cache.clusters_for(&shared, &filter, &visible);
    assert_eq!(again, &first);
    assert_eq!((cache.misses(), cache.hits()), (2, 11));
}

/// A different model object is a different cluster identity even when the
/// corpus is the same: the cache never serves one model's clusters for
/// another without recomputing.
#[test]
fn cluster_cache_identity_includes_the_model() {
    let mut cache = ClusterCache::new();
    let shared = Rc::new(model());
    let other = Rc::new(model());
    let filter = Filter::default();
    let visible = filter.visible_nodes(&shared);

    let first = cache.clusters_for(&shared, &filter, &visible).clone();
    let other_visible = filter.visible_nodes(&other);
    let second = cache.clusters_for(&other, &filter, &other_visible).clone();
    assert_eq!((cache.misses(), cache.hits()), (2, 0));
    assert_eq!(second, first, "the same corpus clusters the same");
    assert_eq!(second, clusters(&other_visible));

    // The first model still hits.
    let again = cache.clusters_for(&shared, &filter, &visible);
    assert_eq!(again, &first);
    assert_eq!((cache.misses(), cache.hits()), (2, 1));
}

/// Filter identities are exact: case-only query variants are distinct
/// identities (a missed reuse is fine; a wrong reuse is not), and each
/// result matches a fresh aggregation of its own visible set.
#[test]
fn cluster_cache_filter_identity_is_exact() {
    let mut cache = ClusterCache::new();
    let shared = Rc::new(model());
    let mut upper = Filter::default();
    upper.set_query(Some("MEM".to_string()));
    let mut lower = Filter::default();
    lower.set_query(Some("mem".to_string()));
    let visible_upper = upper.visible_nodes(&shared);
    let visible_lower = lower.visible_nodes(&shared);
    assert!(!visible_upper.is_empty(), "the fixture carries mem_* ids");

    let ca = cache.clusters_for(&shared, &upper, &visible_upper).clone();
    let cb = cache.clusters_for(&shared, &lower, &visible_lower).clone();
    assert_eq!((cache.misses(), cache.hits()), (2, 0));
    assert_eq!(ca, clusters(&visible_upper));
    assert_eq!(cb, clusters(&visible_lower));
    assert_eq!(
        ca, cb,
        "case-insensitive search keeps the same nodes visible"
    );
}

/// The cluster cache is bounded: distinct (model, filter) identities
/// beyond the cap start it over, so a long-lived view cannot grow it
/// without limit.
#[test]
fn cluster_cache_is_bounded() {
    let mut cache = ClusterCache::new();
    let shared = Rc::new(model());
    for i in 0..(CLUSTER_CACHE_MAX_ENTRIES + 4) {
        let mut filter = Filter::default();
        filter.set_query(Some(format!("no-such-record-{i}")));
        let visible = filter.visible_nodes(&shared);
        let _ = cache.clusters_for(&shared, &filter, &visible);
    }
    assert!(
        cache.len() <= CLUSTER_CACHE_MAX_ENTRIES,
        "cache grew past the cap: {}",
        cache.len()
    );
}
