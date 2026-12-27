//! Memory graph view model: the data contract of
//! `design/memory-view/GPUI-NOTES.md` §1, with deserialization,
//! validation, deterministic ordering, filters and interaction state.
//!
//! The model is pure data: read-only, no I/O beyond loading a JSON
//! document, no window, no globals. The view (`crate::view`) consumes it
//! as a render input and never writes back (GPUI-NOTES: "the view never
//! writes").
//!
//! Schema (`rhizoma-view/1`, top-level object with `nodes` and `edges`):
//!
//! ```text
//! Node { id, kind: semantic|episodic|procedural|relational,
//!        layer: L0|L1|L2|L3|L4|L5, state: current|superseded|flagged,
//!        title, content, salience 0..1, valence -1..1, confidence 0..1,
//!        trust?, scope?, valid_from, invalid_at?, created,
//!        source_path?, hash?, ingested_at?, recorded_via?, history[], tags[] }
//! Edge { id, from, to, rel (alias: kind), weight 0..1, valid_from,
//!        invalid_at?, verdict? }
//! ```
//!
//! Required fields per the design contract: node `id`, `kind`, `layer`,
//! `state`, `title`, `content`, `salience`, `valence`, `confidence`,
//! `valid_from`, `created`; edge `id`, `from`, `to`, `rel`, `weight`,
//! `valid_from`. `invalid_at = null`/absent means the validity window is
//! open ("vigente"); `state=superseded` marks a node whose own window is
//! closed; `flagged` is parked for human review; `verdict` carries the
//! closed `contradiction.decide` vocabulary upstream (never enforced here,
//! it belongs to the exporter's contract).

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::path::Path;

use serde::Serialize;
use serde::{Deserialize, Deserializer, de::Visitor};

pub type NodeId = String;
pub type EdgeId = String;

/// Canonical schema id of a Rhizoma view document.
pub const SCHEMA_ID: &str = "rhizoma-view/1";
/// Legacy schema id: views exported before the Rhizoma rebrand keep
/// loading through it.
pub const LEGACY_SCHEMA_ID: &str = "jai-memory-view/1";

/// Node kind — the colour axis of every layout (GPUI-NOTES §3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Semantic,
    Episodic,
    Procedural,
    Relational,
}

impl Kind {
    /// Design order: `semantic, episodic, procedural, relational`
    /// (GPUI-NOTES §4, layout 02's per-layer sort).
    pub const ALL: [Kind; 4] = [
        Kind::Semantic,
        Kind::Episodic,
        Kind::Procedural,
        Kind::Relational,
    ];

    pub fn order(self) -> usize {
        self as usize
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Semantic => "semantic",
            Kind::Episodic => "episodic",
            Kind::Procedural => "procedural",
            Kind::Relational => "relational",
        }
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Memory layer L0–L5 (working · short_term · long_term · knowledge ·
/// episodic · relational), the position axis of the layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Layer {
    L0,
    L1,
    L2,
    L3,
    L4,
    L5,
}

impl Layer {
    pub const ALL: [Layer; 6] = [
        Layer::L0,
        Layer::L1,
        Layer::L2,
        Layer::L3,
        Layer::L4,
        Layer::L5,
    ];

    pub fn index(self) -> u8 {
        self as u8
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Layer::L0 => "L0",
            Layer::L1 => "L1",
            Layer::L2 => "L2",
            Layer::L3 => "L3",
            Layer::L4 => "L4",
            Layer::L5 => "L5",
        }
    }
}

impl fmt::Display for Layer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Record state (GPUI-NOTES §1): `current`, `superseded` (own validity
/// window closed), `flagged` (parked for human review).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Current,
    Superseded,
    Flagged,
}

impl State {
    pub fn as_str(self) -> &'static str {
        match self {
            State::Current => "current",
            State::Superseded => "superseded",
            State::Flagged => "flagged",
        }
    }
}

impl fmt::Display for State {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Host scope of a record (project / agent / user / visibility). Optional
/// on nodes; the filter rail shows it and filtering matches exactly on the
/// keys a filter sets (the shipped `scope_matches` semantics).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scope {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visibility: Option<String>,
}

impl Scope {
    /// Exact match on every key this scope sets. A node without a scope
    /// never matches a filter scope; keys absent from `filter` are ignored.
    pub fn matches(&self, node_scope: &Option<Scope>) -> bool {
        let Some(node) = node_scope else {
            return false;
        };
        self.project
            .as_deref()
            .map(|p| node.project.as_deref() == Some(p))
            .unwrap_or(true)
            && self
                .agent
                .as_deref()
                .map(|a| node.agent.as_deref() == Some(a))
                .unwrap_or(true)
            && self
                .user
                .as_deref()
                .map(|u| node.user.as_deref() == Some(u))
                .unwrap_or(true)
            && self
                .visibility
                .as_deref()
                .map(|v| node.visibility.as_deref() == Some(v))
                .unwrap_or(true)
    }
}

/// One memory record as the view consumes it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub id: NodeId,
    pub kind: Kind,
    pub layer: Layer,
    pub state: State,
    pub title: String,
    pub content: String,
    /// 0..1 — node radius encoding (GPUI-NOTES §3).
    pub salience: f32,
    /// -1..1 — inspector metric only, never a hue shift.
    pub valence: f32,
    /// 0..1 — inspector metric with bar.
    pub confidence: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<Scope>,
    /// Start of the record's own validity window (required). An ISO-8601
    /// string or an epoch-millisecond number (G1: the store's native
    /// unit); the raw text is kept and [`crate::time`] reads it.
    #[serde(deserialize_with = "instant_string")]
    pub valid_from: String,
    /// End of the validity window; absent/null = open ("vigente").
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "instant_option"
    )]
    pub invalid_at: Option<String>,
    /// Record creation timestamp (layout 03's time axis). ISO-8601 or
    /// epoch milliseconds, kept as raw text.
    #[serde(deserialize_with = "instant_string")]
    pub created: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ingested_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recorded_via: Option<String>,
    #[serde(default)]
    pub history: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// One bitemporal relation between two nodes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Edge {
    pub id: EdgeId,
    pub from: NodeId,
    pub to: NodeId,
    /// Relation name; `kind` is accepted as an alias for exporters that
    /// spell it that way (the design contract names it `rel`).
    #[serde(alias = "kind")]
    pub rel: String,
    /// 0..1.
    pub weight: f32,
    /// ISO-8601 or epoch milliseconds (G1), kept as raw text.
    #[serde(deserialize_with = "instant_string")]
    pub valid_from: String,
    /// Closed window when set: the edge paints dashed and muted. ISO-8601
    /// or epoch milliseconds.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "instant_option"
    )]
    pub invalid_at: Option<String>,
    /// Closed `contradiction.decide` vocabulary upstream (e.g.
    /// `temporal_change`); opaque here, counted as a conflict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
}

/// Validation / parse failure. A bad graph never panics: the caller gets
/// the reason as data (the repo's "counts and errors are data" rule).
#[derive(Debug, Clone)]
pub struct ModelError {
    pub message: String,
}

impl ModelError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid memory graph: {}", self.message)
    }
}

impl std::error::Error for ModelError {}

impl From<serde_json::Error> for ModelError {
    fn from(e: serde_json::Error) -> Self {
        ModelError::new(e.to_string())
    }
}

/// Date-field deserialization (G1): a record instant arrives either as an
/// ISO-8601 string or as an epoch-millisecond number (the store's native
/// unit). The raw text is kept — numbers are stored in their decimal form
/// — and [`crate::time::parse_instant_ms`] reads it wherever a date is
/// rendered. Accepting numbers is additive: documents of strings parse
/// exactly as before.
fn instant_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_any(InstantVisitor)
}

/// [`instant_string`] for the optional (`Option<String>`) date fields:
/// JSON `null` and absence both read as `None`.
fn instant_option<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_option(InstantOptionVisitor)
}

struct InstantVisitor;

impl<'de> Visitor<'de> for InstantVisitor {
    type Value = String;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("an ISO-8601 instant string or an epoch-millisecond number")
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<String, E> {
        Ok(v.to_owned())
    }

    fn visit_string<E: serde::de::Error>(self, v: String) -> Result<String, E> {
        Ok(v)
    }

    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<String, E> {
        Ok(v.to_string())
    }

    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<String, E> {
        Ok(v.to_string())
    }

    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<String, E> {
        if v.is_finite() && v.fract() == 0.0 && v.abs() < 9.2e18 {
            Ok(format!("{}", v as i64))
        } else {
            Err(E::custom(
                "epoch-millisecond instants must be integer values",
            ))
        }
    }
}

struct InstantOptionVisitor;

impl<'de> Visitor<'de> for InstantOptionVisitor {
    type Value = Option<String>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("an ISO-8601 instant string, an epoch-millisecond number, or null")
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Option<String>, E> {
        Ok(None)
    }

    fn visit_none<E: serde::de::Error>(self) -> Result<Option<String>, E> {
        Ok(None)
    }

    fn visit_some<D2: Deserializer<'de>>(
        self,
        deserializer: D2,
    ) -> Result<Option<String>, D2::Error> {
        instant_string(deserializer).map(Some)
    }
}

/// The validated, deterministically ordered memory graph.
///
/// Nodes are ordered by `(layer, kind order, salience desc, id asc)` — the
/// layout 01 sort — and edges by `(from, to, rel, id)`. Two parses of the
/// same document, in any input order, produce identical ordering.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MemoryGraphModel {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    /// The optional Gaia block (G8); `None` when the document carries
    /// none.
    gaia: Option<crate::gaia::GaiaValue>,
    index: HashMap<NodeId, usize>,
}

#[derive(Deserialize)]
struct GraphJson {
    /// Optional; when present it must be [`SCHEMA_ID`] or the legacy
    /// [`LEGACY_SCHEMA_ID`] (validated in [`MemoryGraphModel::from_json_str`]).
    #[serde(default)]
    schema: Option<String>,
    #[serde(default)]
    nodes: Vec<Node>,
    #[serde(default)]
    edges: Vec<Edge>,
    /// The optional Gaia block (G8). Absent in old documents; every
    /// field inside it is optional too.
    #[serde(default)]
    gaia: Option<crate::gaia::GaiaValue>,
}

impl MemoryGraphModel {
    pub fn empty() -> Self {
        Self::default()
    }

    /// Parse and validate a graph document. The optional top-level `schema`
    /// key must carry [`SCHEMA_ID`] (`rhizoma-view/1`) or the legacy
    /// [`LEGACY_SCHEMA_ID`] (`jai-memory-view/1`, so an old exported view
    /// still loads); any other id is rejected. Other unknown top-level keys
    /// are ignored; closed vocabularies are enforced by serde.
    pub fn from_json_str(source: &str) -> Result<Self, ModelError> {
        let raw: GraphJson = serde_json::from_str(source)?;
        if let Some(schema) = raw.schema.as_deref() {
            if schema != SCHEMA_ID && schema != LEGACY_SCHEMA_ID {
                return Err(ModelError::new(format!(
                    "unsupported schema {schema:?}: expected {SCHEMA_ID:?} or the legacy {LEGACY_SCHEMA_ID:?}"
                )));
            }
        }
        Self::from_parts(raw.nodes, raw.edges, raw.gaia)
    }

    pub fn from_json_path(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let path = path.as_ref();
        let source = std::fs::read_to_string(path)
            .map_err(|e| ModelError::new(format!("{}: {e}", path.display())))?;
        Self::from_json_str(&source)
    }

    fn from_parts(
        nodes: Vec<Node>,
        edges: Vec<Edge>,
        gaia: Option<crate::gaia::GaiaValue>,
    ) -> Result<Self, ModelError> {
        validate(&nodes, &edges)?;

        let mut nodes = nodes;
        nodes.sort_by(|a, b| {
            a.layer
                .index()
                .cmp(&b.layer.index())
                .then(a.kind.order().cmp(&b.kind.order()))
                .then(
                    b.salience
                        .partial_cmp(&a.salience)
                        .unwrap_or(std::cmp::Ordering::Equal),
                )
                .then(a.id.cmp(&b.id))
        });

        let mut edges = edges;
        edges.sort_by(|a, b| (&a.from, &a.to, &a.rel, &a.id).cmp(&(&b.from, &b.to, &b.rel, &b.id)));

        let index = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id.clone(), i))
            .collect();
        Ok(Self {
            nodes,
            edges,
            gaia,
            index,
        })
    }

    /// The optional Gaia block (G8).
    pub fn gaia(&self) -> Option<&crate::gaia::GaiaValue> {
        self.gaia.as_ref()
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    pub fn node(&self, id: &str) -> Option<&Node> {
        self.index.get(id).map(|i| &self.nodes[*i])
    }

    /// Counts for the status bar (GPUI-NOTES §6): every number is render
    /// input, computed here so panels and canvas agree.
    pub fn status_counts(&self) -> StatusCounts {
        let mut c = StatusCounts {
            nodes: self.nodes.len(),
            edges: self.edges.len(),
            ..Default::default()
        };
        for n in &self.nodes {
            match n.state {
                State::Superseded => c.superseded += 1,
                State::Flagged => c.flagged += 1,
                State::Current => {}
            }
        }
        for e in &self.edges {
            if e.invalid_at.is_some() {
                c.invalidated_edges += 1;
            }
            if e.verdict.is_some() {
                c.conflict_edges += 1;
            }
        }
        c
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StatusCounts {
    pub nodes: usize,
    pub edges: usize,
    pub superseded: usize,
    pub flagged: usize,
    pub invalidated_edges: usize,
    pub conflict_edges: usize,
}

fn check_range(name: &str, id: &str, value: f32, lo: f32, hi: f32) -> Result<(), ModelError> {
    // NaN fails both comparisons, so it is rejected here too.
    if !(value >= lo && value <= hi) {
        return Err(ModelError::new(format!(
            "node {id}: {name} {value} out of range [{lo}, {hi}]"
        )));
    }
    Ok(())
}

fn validate(nodes: &[Node], edges: &[Edge]) -> Result<(), ModelError> {
    let mut node_ids = BTreeSet::new();
    for n in nodes {
        if n.id.trim().is_empty() {
            return Err(ModelError::new("node id must not be empty"));
        }
        if !node_ids.insert(n.id.clone()) {
            return Err(ModelError::new(format!("duplicate node id {}", n.id)));
        }
        if n.valid_from.trim().is_empty() {
            return Err(ModelError::new(format!(
                "node {}: valid_from must not be empty",
                n.id
            )));
        }
        check_range("salience", &n.id, n.salience, 0.0, 1.0)?;
        check_range("valence", &n.id, n.valence, -1.0, 1.0)?;
        check_range("confidence", &n.id, n.confidence, 0.0, 1.0)?;
        if let Some(t) = n.trust {
            check_range("trust", &n.id, t, 0.0, 1.0)?;
        }
    }

    let mut edge_ids = BTreeSet::new();
    for e in edges {
        if e.id.trim().is_empty() {
            return Err(ModelError::new("edge id must not be empty"));
        }
        if !edge_ids.insert(e.id.clone()) {
            return Err(ModelError::new(format!("duplicate edge id {}", e.id)));
        }
        if !node_ids.contains(&e.from) {
            return Err(ModelError::new(format!(
                "edge {}: unknown endpoint {}",
                e.id, e.from
            )));
        }
        if !node_ids.contains(&e.to) {
            return Err(ModelError::new(format!(
                "edge {}: unknown endpoint {}",
                e.id, e.to
            )));
        }
        if e.from == e.to {
            return Err(ModelError::new(format!(
                "edge {}: self-loop on {}",
                e.id, e.from
            )));
        }
        if e.valid_from.trim().is_empty() {
            return Err(ModelError::new(format!(
                "edge {}: valid_from must not be empty",
                e.id
            )));
        }
        if !(e.weight >= 0.0 && e.weight <= 1.0) {
            return Err(ModelError::new(format!(
                "edge {}: weight {} out of range [0, 1]",
                e.id, e.weight
            )));
        }
    }
    Ok(())
}

/// Visible-vs-total counts for the status bar and the rail counter
/// (GPUI-NOTES §5: "visible counters `n de 16 memorias · m aristas` update
/// live"). Totals are the full corpus; visible follows the filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisibleCounts {
    pub nodes: usize,
    pub edges: usize,
    pub total_nodes: usize,
    pub total_edges: usize,
}

/// The search predicate (G2): a case-insensitive substring match over the
/// node's `id`, `title`, `content` and joined `tags`. A blank query
/// matches every node. Deterministic and pure — the rail, the canvas and
/// the tests all read this one predicate.
pub fn search_matches(node: &Node, query: &str) -> bool {
    let q = query.trim();
    if q.is_empty() {
        return true;
    }
    let q = q.to_lowercase();
    let haystack = format!(
        "{} {} {} {}",
        node.id,
        node.title,
        node.content,
        node.tags.join(" ")
    )
    .to_lowercase();
    haystack.contains(&q)
}

/// Visibility filter for the rail (GPUI-NOTES §5): empty sets mean "all".
/// Filters hide nodes and their incident edges without recomputing
/// positions; a search is [`search_matches`] over the node text.
///
/// Toggle semantics (T43): an empty set means "all"; toggling an item while
/// its set is empty activates only that item, and later toggles add or
/// remove. [`Filter::clear`] resets every criterion — the no-match state
/// never erases the user's criteria on its own (GPUI-NOTES §6).
#[derive(Clone, Debug, Default)]
pub struct Filter {
    pub layers: BTreeSet<Layer>,
    pub kinds: BTreeSet<Kind>,
    pub states: BTreeSet<State>,
    pub min_salience: Option<f32>,
    pub scope: Option<Scope>,
    pub query: Option<String>,
}

impl Filter {
    pub fn matches_node(&self, node: &Node) -> bool {
        if !self.layers.is_empty() && !self.layers.contains(&node.layer) {
            return false;
        }
        if !self.kinds.is_empty() && !self.kinds.contains(&node.kind) {
            return false;
        }
        if !self.states.is_empty() && !self.states.contains(&node.state) {
            return false;
        }
        if let Some(min) = self.min_salience {
            if node.salience < min {
                return false;
            }
        }
        if let Some(scope) = &self.scope {
            if !scope.matches(&node.scope) {
                return false;
            }
        }
        if let Some(q) = &self.query {
            if !search_matches(node, q) {
                return false;
            }
        }
        true
    }

    /// Visible nodes, in the model's deterministic order.
    pub fn visible_nodes<'a>(&self, model: &'a MemoryGraphModel) -> Vec<&'a Node> {
        model
            .nodes()
            .iter()
            .filter(|n| self.matches_node(n))
            .collect()
    }

    /// Visible edges: both endpoints visible.
    pub fn visible_edges<'a>(&self, model: &'a MemoryGraphModel) -> Vec<&'a Edge> {
        let visible: BTreeSet<NodeId> = self
            .visible_nodes(model)
            .into_iter()
            .map(|n| n.id.clone())
            .collect();
        model
            .edges()
            .iter()
            .filter(|e| visible.contains(&e.from) && visible.contains(&e.to))
            .collect()
    }

    /// Visible and total counts in one pass, for the rail counter and the
    /// status bar.
    pub fn visible_counts(&self, model: &MemoryGraphModel) -> VisibleCounts {
        VisibleCounts {
            nodes: self.visible_nodes(model).len(),
            edges: self.visible_edges(model).len(),
            total_nodes: model.nodes().len(),
            total_edges: model.edges().len(),
        }
    }

    /// Whether any criterion is set (a criterion-free filter is "all").
    pub fn is_active(&self) -> bool {
        !self.layers.is_empty()
            || !self.kinds.is_empty()
            || !self.states.is_empty()
            || self.min_salience.is_some()
            || self.scope.is_some()
            || self.query.is_some()
    }

    /// Toggle a layer in the active set; reports whether the set changed.
    pub fn toggle_layer(&mut self, layer: Layer) -> bool {
        toggle_in(&mut self.layers, layer)
    }

    /// Toggle a kind in the active set; reports whether the set changed.
    pub fn toggle_kind(&mut self, kind: Kind) -> bool {
        toggle_in(&mut self.kinds, kind)
    }

    /// Toggle a state in the active set; reports whether the set changed.
    pub fn toggle_state(&mut self, state: State) -> bool {
        toggle_in(&mut self.states, state)
    }

    /// Set (or clear, with `None`) the salience minimum; reports whether
    /// anything changed.
    pub fn set_min_salience(&mut self, min: Option<f32>) -> bool {
        if self.min_salience == min {
            return false;
        }
        self.min_salience = min;
        true
    }

    /// Set (or clear, with `None`) the search query; reports whether
    /// anything changed. The query is kept as typed — internal and
    /// trailing spaces are real keystrokes (G2: the old trim lost the
    /// space between typed words, so multi-word searches never matched);
    /// only an all-whitespace query clears it. Comparison is
    /// case-insensitive, so a case-only change is a no-op.
    pub fn set_query(&mut self, query: Option<String>) -> bool {
        let next = query.filter(|q| !q.trim().is_empty());
        let unchanged = match (&self.query, &next) {
            (None, None) => true,
            (Some(a), Some(b)) => a.to_lowercase() == b.to_lowercase(),
            _ => false,
        };
        if unchanged {
            return false;
        }
        self.query = next;
        true
    }

    /// Reset every criterion (the explicit reset of the no-match state,
    /// GPUI-NOTES §6).
    pub fn clear(&mut self) {
        *self = Filter::default();
    }
}

/// Add or remove `item` from `set`; always changes the set.
fn toggle_in<T: Ord>(set: &mut BTreeSet<T>, item: T) -> bool {
    if set.contains(&item) {
        set.remove(&item);
    } else {
        set.insert(item);
    }
    true
}

/// Selection and hover state. Selection is independent from focus and from
/// hover (GPUI-NOTES §5); the setters report whether anything changed so
/// the view can skip a repaint.
#[derive(Clone, Debug, Default)]
pub struct Interaction {
    pub selected: Option<NodeId>,
    pub hovered: Option<NodeId>,
}

impl Interaction {
    pub fn select(&mut self, id: Option<NodeId>) -> bool {
        if self.selected == id {
            return false;
        }
        self.selected = id;
        true
    }

    pub fn hover(&mut self, id: Option<NodeId>) -> bool {
        if self.hovered == id {
            return false;
        }
        self.hovered = id;
        true
    }

    pub fn clear(&mut self) {
        self.selected = None;
        self.hovered = None;
    }
}
