//! The no-relations aggregation (G4): when the store carries no edges the
//! graph is a point cloud, so the view aggregates the nodes into clusters
//! instead of drawing every node on top of every other.
//!
//! A cluster is a `(kind, layer)` group with its count and the day range
//! of its members; [`clusters_by_day`] is the day grouping. Both are pure
//! and deterministic — the same visible set always yields the same
//! clusters, in the design order (kind, then layer).
//!
//! [`ClusterCache`] memoizes the aggregation per visible-set identity so
//! repeated frames with the same visible set reuse the result instead of
//! re-running the BTreeMap + sort aggregation per frame.

use std::collections::BTreeMap;
use std::rc::Rc;

use crate::model::{Filter, Kind, Layer, MemoryGraphModel, Node};
use crate::time::{day_of_ms, parse_instant_ms};

/// One aggregated cluster of the no-relations view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cluster {
    pub kind: Kind,
    pub layer: Layer,
    /// Members of the cluster.
    pub count: usize,
    /// Earliest created day (`YYYY-MM-DD`) among the members, when any
    /// `created` parses.
    pub first_day: Option<String>,
    /// Latest created day, when any `created` parses.
    pub last_day: Option<String>,
    /// Display label: `kind · layer`.
    pub label: String,
}

/// One calendar-day group of the day aggregation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DayCluster {
    /// The day (`YYYY-MM-DD`).
    pub day: String,
    /// Members created that day.
    pub count: usize,
}

/// Aggregate nodes into `(kind, layer)` clusters with counts and day
/// ranges. Deterministic order: kind design order, then layer index.
/// Nodes whose `created` does not parse stay counted but do not move the
/// day range.
pub fn clusters(nodes: &[&Node]) -> Vec<Cluster> {
    let mut groups: BTreeMap<(usize, u8), Vec<&Node>> = BTreeMap::new();
    for node in nodes {
        groups
            .entry((node.kind.order(), node.layer.index()))
            .or_default()
            .push(node);
    }
    let mut out: Vec<Cluster> = groups
        .into_iter()
        .map(|((kind_order, layer_index), members)| {
            let kind = Kind::ALL[kind_order];
            let layer = Layer::ALL[layer_index as usize];
            let mut first: Option<i64> = None;
            let mut last: Option<i64> = None;
            for node in &members {
                if let Some(ms) = parse_instant_ms(&node.created) {
                    first = Some(first.map_or(ms, |f: i64| f.min(ms)));
                    last = Some(last.map_or(ms, |l: i64| l.max(ms)));
                }
            }
            Cluster {
                kind,
                layer,
                count: members.len(),
                first_day: first.map(day_of_ms),
                last_day: last.map(day_of_ms),
                label: format!("{kind} · {layer}"),
            }
        })
        .collect();
    out.sort_by(|a, b| {
        a.kind
            .order()
            .cmp(&b.kind.order())
            .then(a.layer.index().cmp(&b.layer.index()))
    });
    out
}

/// Aggregate nodes by calendar day (the day grouping), ordered by day.
/// Nodes whose `created` does not parse contribute to no day.
pub fn clusters_by_day(nodes: &[&Node]) -> Vec<DayCluster> {
    let mut days: BTreeMap<String, usize> = BTreeMap::new();
    for node in nodes {
        if let Some(ms) = parse_instant_ms(&node.created) {
            *days.entry(day_of_ms(ms)).or_insert(0) += 1;
        }
    }
    days.into_iter()
        .map(|(day, count)| DayCluster { day, count })
        .collect()
}

/// Bubble radius for a cluster count (G4): sqrt-scaled so a 935-node
/// cluster reads as big without swallowing the canvas, clamped to a
/// readable range.
pub fn cluster_radius(count: usize) -> f32 {
    (8.0 + (count as f32).sqrt() * 1.1).clamp(8.0, 44.0)
}

/// Cap on distinct cached cluster results; beyond it the cache starts
/// over (bounded memory, deterministic — the same policy as
/// [`crate::layout::LAYOUT_CACHE_MAX_ENTRIES`]).
pub const CLUSTER_CACHE_MAX_ENTRIES: usize = 8;

/// The exact identity bytes of a filter: every criterion
/// [`Filter::matches_node`] reads, in canonical (sorted-set) order and
/// length-prefixed. Two filters with identical bytes keep exactly the
/// same nodes visible, and the bytes are small — corpus-independent —
/// so checking them per frame is O(1) in the corpus.
fn filter_identity(filter: &Filter) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(filter.layers.len() as u8);
    for layer in &filter.layers {
        out.push(layer.index());
    }
    out.push(filter.kinds.len() as u8);
    for kind in &filter.kinds {
        out.push(kind.order() as u8);
    }
    out.push(filter.states.len() as u8);
    for state in &filter.states {
        out.push(*state as u8);
    }
    match filter.min_salience {
        Some(min) => {
            out.push(1);
            out.extend_from_slice(&min.to_bits().to_le_bytes());
        }
        None => out.push(0),
    }
    match &filter.scope {
        None => out.push(0),
        Some(scope) => {
            out.push(1);
            for field in [
                scope.project.as_deref(),
                scope.agent.as_deref(),
                scope.user.as_deref(),
                scope.visibility.as_deref(),
            ] {
                match field {
                    None => out.push(0),
                    Some(text) => {
                        out.push(1);
                        out.extend_from_slice(&(text.len() as u32).to_le_bytes());
                        out.extend_from_slice(text.as_bytes());
                    }
                }
            }
        }
    }
    match &filter.query {
        None => out.push(0),
        Some(query) => {
            out.push(1);
            out.extend_from_slice(&(query.len() as u32).to_le_bytes());
            out.extend_from_slice(query.as_bytes());
        }
    }
    out
}

/// One cached cluster result, pinned to the model and filter it was
/// computed from.
struct ClusterCacheEntry {
    /// The model the clusters were computed from, pinned: its address
    /// cannot be reused while this entry lives, so the pointer check is
    /// exact.
    model: Rc<MemoryGraphModel>,
    /// The exact identity bytes of the filter that produced the visible
    /// set ([`filter_identity`]).
    filter_key: Vec<u8>,
    /// The aggregation result — byte-identical to [`clusters`] on the
    /// same visible set.
    clusters: Vec<Cluster>,
}

/// Deterministic cache of cluster results keyed on visible-set identity
/// — `(the pinned model, the filter's exact identity bytes)`. Repeated
/// frames with the same visible set reuse the computed clusters instead
/// of re-running the aggregation (BTreeMap + sort) per frame; a miss
/// computes exactly what [`clusters`] would, so the cache never changes
/// a result.
///
/// The model is part of the identity: two model objects are distinct
/// identities even over the same corpus (each computes its own digest of
/// the visible set once, then reuses it). The filter is compared by
/// exact bytes, never by a digest — a wrong reuse is impossible; a
/// missed reuse (e.g. a case-only query variant) only costs a recompute.
#[derive(Default)]
pub struct ClusterCache {
    entries: Vec<ClusterCacheEntry>,
    hits: u64,
    misses: u64,
}

impl ClusterCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clusters for the visible set of (`model`, `filter`): computed on
    /// the first call for this identity, reused while both are unchanged.
    /// `nodes` is the visible set the caller already derived from the
    /// filter (`Filter::visible_nodes`); the cache never re-derives it —
    /// on a hit it is not even read.
    pub fn clusters_for(
        &mut self,
        model: &Rc<MemoryGraphModel>,
        filter: &Filter,
        nodes: &[&Node],
    ) -> &Vec<Cluster> {
        let filter_key = filter_identity(filter);
        if let Some(index) = self
            .entries
            .iter()
            .position(|entry| Rc::ptr_eq(&entry.model, model) && entry.filter_key == filter_key)
        {
            self.hits += 1;
            return &self.entries[index].clusters;
        }
        self.misses += 1;
        if self.entries.len() >= CLUSTER_CACHE_MAX_ENTRIES {
            self.entries.clear();
        }
        let clusters = clusters(nodes);
        self.entries.push(ClusterCacheEntry {
            model: Rc::clone(model),
            filter_key,
            clusters,
        });
        &self.entries[self.entries.len() - 1].clusters
    }

    /// Cache hits (calls that reused a stored aggregation).
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Cache misses (calls that computed an aggregation).
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Distinct `(model, filter)` identities held.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no entry is held.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
