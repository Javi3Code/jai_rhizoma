//! The no-relations aggregation (G4): when the store carries no edges the
//! graph is a point cloud, so the view aggregates the nodes into clusters
//! instead of drawing every node on top of every other.
//!
//! A cluster is a `(kind, layer)` group with its count and the day range
//! of its members; [`clusters_by_day`] is the day grouping. Both are pure
//! and deterministic — the same visible set always yields the same
//! clusters, in the design order (kind, then layer).

use std::collections::BTreeMap;

use crate::model::{Kind, Layer, Node};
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
