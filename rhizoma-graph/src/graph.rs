//! Derived graph tables on an injected `&rusqlite::Connection` (ADR-003 rule 1,
//! ADR-007).
//!
//! `rhizoma-graph` never depends on `rhizoma-storage` and never owns the
//! canonical schema: it receives a connection at composition time, declares its
//! own derived tables (`graph_meta`, `graph_edges`) and rebuilds them from the
//! canonical `records` projection (`entities`, `relations` and the `Relational`
//! kind-G body). Every edge is disposable: dropping the derived tables loses
//! nothing and [`rebuild_from_records`] restores them byte-for-byte.

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::{EntityKey, KindBody, MemoryId, Relation, RelationKind, SourceRef};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

use crate::canonical::canonical_key;
use crate::error::{GraphError, GraphResult};

/// Version of the derived graph tables. A store declaring any other version is
/// refused loudly (the audited `PRAGMA user_version` convention).
pub const GRAPH_INDEX_VERSION: u32 = 1;

/// Hard bound on traversal depth; larger requests are refused loudly.
pub const MAX_TRAVERSAL_DEPTH: u32 = 16;

/// Default minimum edge weight for traversal (mirrors the shipped
/// `graph_ports.DEFAULT_MIN_WEIGHT`).
pub const DEFAULT_MIN_WEIGHT: f64 = 0.5;

const GRAPH_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS graph_meta (
    key TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS graph_edges (
    from_kind TEXT NOT NULL,
    from_key TEXT NOT NULL,
    to_kind TEXT NOT NULL,
    to_key TEXT NOT NULL,
    kind TEXT NOT NULL,
    weight REAL NOT NULL,
    provenance TEXT NOT NULL,
    PRIMARY KEY (from_kind, from_key, to_kind, to_key, kind)
);
CREATE INDEX IF NOT EXISTS idx_graph_edges_from
    ON graph_edges (from_kind, from_key);
CREATE INDEX IF NOT EXISTS idx_graph_edges_to
    ON graph_edges (to_kind, to_key);
"#;

/// Kind of node an edge endpoint points at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    /// A canonical memory record (`records.id`).
    Record,
    /// A canonicalized entity key (resolve-only, never invented).
    Entity,
}

impl NodeKind {
    /// Every node kind.
    pub const ALL: [NodeKind; 2] = [NodeKind::Record, NodeKind::Entity];

    /// Closed serialized name stored in `graph_edges`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Record => "record",
            Self::Entity => "entity",
        }
    }

    /// Parses a stored node kind name.
    pub fn parse(raw: &str) -> GraphResult<Self> {
        match raw {
            "record" => Ok(Self::Record),
            "entity" => Ok(Self::Entity),
            other => Err(GraphError::CorruptEdge(format!(
                "unknown node kind {other:?}"
            ))),
        }
    }
}

/// One graph endpoint: its kind plus its canonical key.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeRef {
    /// Endpoint kind.
    pub kind: NodeKind,
    /// Canonical key: record id verbatim, or the canonicalized entity key.
    pub key: String,
}

impl NodeRef {
    /// Validated constructor: record ids keep their stable identity verbatim,
    /// entity keys go through [`canonical_key`] (resolve-only) and both enforce
    /// the domain identifier bounds.
    pub fn new(kind: NodeKind, raw: &str) -> GraphResult<Self> {
        let key = match kind {
            NodeKind::Record => MemoryId::new(raw)
                .map_err(|error| GraphError::InvalidKey {
                    kind: "record",
                    reason: error.to_string(),
                })?
                .as_str()
                .to_string(),
            NodeKind::Entity => {
                let canonical = canonical_key(raw)?;
                EntityKey::new(canonical)
                    .map_err(|error| GraphError::InvalidKey {
                        kind: "entity",
                        reason: error.to_string(),
                    })?
                    .as_str()
                    .to_string()
            }
        };
        Ok(Self { kind, key })
    }

    /// Node for an already validated record identifier.
    pub fn record(id: &MemoryId) -> Self {
        Self {
            kind: NodeKind::Record,
            key: id.as_str().to_string(),
        }
    }

    /// Node for a raw record identifier (validated, never casefolded).
    pub fn record_key(raw: &str) -> GraphResult<Self> {
        Self::new(NodeKind::Record, raw)
    }

    /// Node for an entity surface form (canonicalized).
    pub fn entity(raw: &str) -> GraphResult<Self> {
        Self::new(NodeKind::Entity, raw)
    }

    /// Re-validates and re-canonicalizes this reference.
    pub fn normalize(&self) -> GraphResult<Self> {
        Self::new(self.kind, &self.key)
    }
}

/// One typed, weighted edge between two graph nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphEdge {
    /// Source endpoint.
    pub from: NodeRef,
    /// Target endpoint.
    pub to: NodeRef,
    /// Closed relation vocabulary.
    pub kind: RelationKind,
    /// Edge weight within `[0, 1]`.
    pub weight: f64,
    /// Provenance of the edge (canonical `SourceRef`).
    pub provenance: SourceRef,
}

impl GraphEdge {
    /// Validated constructor: finite weight in `[0, 1]` and valid provenance.
    pub fn new(
        from: NodeRef,
        to: NodeRef,
        kind: RelationKind,
        weight: f64,
        provenance: SourceRef,
    ) -> GraphResult<Self> {
        validate_weight("edge.weight", weight)?;
        provenance
            .validate()
            .map_err(|error| GraphError::InvalidProvenance(error.to_string()))?;
        Ok(Self {
            from,
            to,
            kind,
            weight,
            provenance,
        })
    }

    /// Canonical form used before every write.
    fn normalized(&self) -> GraphResult<Self> {
        Self::new(
            self.from.normalize()?,
            self.to.normalize()?,
            self.kind,
            self.weight,
            self.provenance.clone(),
        )
    }
}

/// Identity tuple of a derived edge row.
type EdgeKey = (NodeRef, NodeRef, String);

fn edge_key(edge: &GraphEdge) -> EdgeKey {
    (
        edge.from.clone(),
        edge.to.clone(),
        edge.kind.as_str().to_string(),
    )
}

fn validate_weight(field: &'static str, weight: f64) -> GraphResult<()> {
    if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
        return Err(GraphError::InvalidWeight {
            field,
            value: weight,
        });
    }
    Ok(())
}

fn kind_from_name(raw: &str) -> GraphResult<RelationKind> {
    RelationKind::ALL
        .into_iter()
        .find(|kind| kind.as_str() == raw)
        .ok_or_else(|| GraphError::UnknownEdgeKind(raw.to_string()))
}

fn table_exists(conn: &Connection, name: &str) -> GraphResult<bool> {
    let count: i64 = conn.query_row(
        "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
        [name],
        |row| row.get(0),
    )?;
    Ok(count > 0)
}

fn read_index_version(conn: &Connection) -> GraphResult<Option<String>> {
    match conn.query_row(
        "SELECT value FROM graph_meta WHERE key = 'index_version'",
        [],
        |row| row.get(0),
    ) {
        Ok(value) => Ok(Some(value)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Creates the derived graph tables (idempotent) and records the index version.
///
/// A store declaring a different `index_version` is refused with
/// [`GraphError::IndexVersionMismatch`].
pub fn ensure_graph_schema(conn: &Connection) -> GraphResult<()> {
    conn.execute_batch(GRAPH_SCHEMA_SQL)?;
    match read_index_version(conn)? {
        None => {
            conn.execute(
                "INSERT INTO graph_meta (key, value) VALUES ('index_version', ?1)",
                [GRAPH_INDEX_VERSION.to_string()],
            )?;
        }
        Some(raw) => {
            let found: u32 = raw.parse().map_err(|_| {
                GraphError::CorruptEdge(format!("graph index_version is not a number: {raw:?}"))
            })?;
            if found != GRAPH_INDEX_VERSION {
                return Err(GraphError::IndexVersionMismatch {
                    found,
                    expected: GRAPH_INDEX_VERSION,
                });
            }
        }
    }
    Ok(())
}

fn require_graph_schema(conn: &Connection) -> GraphResult<()> {
    if !table_exists(conn, "graph_edges")? || !table_exists(conn, "graph_meta")? {
        return Err(GraphError::MissingSchema);
    }
    Ok(())
}

/// Inserts or replaces one derived edge by its identity
/// `(from, to, kind)`.
pub fn upsert_edge(conn: &Connection, edge: &GraphEdge) -> GraphResult<()> {
    require_graph_schema(conn)?;
    let edge = edge.normalized()?;
    write_edge(conn, &edge)
}

fn write_edge(conn: &Connection, edge: &GraphEdge) -> GraphResult<()> {
    let provenance = serde_json::to_string(&edge.provenance)
        .map_err(|error| GraphError::Serialization(format!("provenance: {error}")))?;
    conn.execute(
        "INSERT INTO graph_edges \
             (from_kind, from_key, to_kind, to_key, kind, weight, provenance) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7) \
         ON CONFLICT(from_kind, from_key, to_kind, to_key, kind) \
         DO UPDATE SET weight = excluded.weight, provenance = excluded.provenance",
        params![
            edge.from.kind.as_str(),
            edge.from.key,
            edge.to.kind.as_str(),
            edge.to.key,
            edge.kind.as_str(),
            edge.weight,
            provenance,
        ],
    )?;
    Ok(())
}

/// Deletes one derived edge by identity; returns whether a row was removed.
pub fn delete_edge(conn: &Connection, edge: &GraphEdge) -> GraphResult<bool> {
    require_graph_schema(conn)?;
    let edge = edge.normalized()?;
    let removed = conn.execute(
        "DELETE FROM graph_edges \
         WHERE from_kind = ?1 AND from_key = ?2 \
           AND to_kind = ?3 AND to_key = ?4 AND kind = ?5",
        params![
            edge.from.kind.as_str(),
            edge.from.key,
            edge.to.kind.as_str(),
            edge.to.key,
            edge.kind.as_str(),
        ],
    )?;
    Ok(removed > 0)
}

type RawEdgeRow = (String, String, String, String, String, f64, String);

fn raw_edge_rows(conn: &Connection) -> GraphResult<Vec<RawEdgeRow>> {
    let mut statement = conn.prepare(
        "SELECT from_kind, from_key, to_kind, to_key, kind, weight, provenance \
         FROM graph_edges \
         ORDER BY from_kind, from_key, to_kind, to_key, kind",
    )?;
    let rows = statement
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, f64>(5)?,
                row.get::<_, String>(6)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Strict node decode: refuses unknown kinds, invalid keys and non-canonical
/// stored entity keys (a corrupted derived row must never be silently fixed).
fn decode_node(kind: &str, key: &str) -> GraphResult<NodeRef> {
    let node_kind = NodeKind::parse(kind)?;
    let node = NodeRef::new(node_kind, key)?;
    if node.key != key {
        return Err(GraphError::CorruptEdge(format!(
            "non-canonical node key {key:?} in graph_edges"
        )));
    }
    Ok(node)
}

fn decode_provenance(raw: &str) -> GraphResult<SourceRef> {
    serde_json::from_str(raw).map_err(|error| GraphError::CorruptEdge(format!("corrupt provenance: {error}")))
}

fn load_edges(conn: &Connection) -> GraphResult<Vec<GraphEdge>> {
    require_graph_schema(conn)?;
    let mut edges: Vec<GraphEdge> = Vec::new();
    for (from_kind, from_key, to_kind, to_key, kind, weight, provenance) in raw_edge_rows(conn)? {
        edges.push(GraphEdge::new(
            decode_node(&from_kind, &from_key)?,
            decode_node(&to_kind, &to_key)?,
            kind_from_name(&kind)?,
            weight,
            decode_provenance(&provenance)?,
        )?);
    }
    Ok(edges)
}

/// In-memory adjacency projection derived from the `graph_edges` table.
#[derive(Debug, Clone, Default)]
pub struct AdjacencyProjection {
    edges: Vec<GraphEdge>,
    outgoing: BTreeMap<NodeRef, Vec<usize>>,
    nodes: BTreeSet<NodeRef>,
}

impl AdjacencyProjection {
    /// Every edge in deterministic order: source, kind, target.
    pub fn edges(&self) -> &[GraphEdge] {
        &self.edges
    }

    /// Outgoing edges of `node` in deterministic order.
    pub fn outgoing(&self, node: &NodeRef) -> Vec<&GraphEdge> {
        let Ok(node) = node.normalize() else {
            return Vec::new();
        };
        self.outgoing
            .get(&node)
            .map(|indices| indices.iter().map(|index| &self.edges[*index]).collect())
            .unwrap_or_default()
    }

    /// Number of projected edges.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Number of distinct endpoint nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// True when `node` appears as an endpoint of any projected edge.
    pub fn contains_node(&self, node: &NodeRef) -> bool {
        node.normalize()
            .map(|normalized| self.nodes.contains(&normalized))
            .unwrap_or(false)
    }
}

/// Projects the derived edge table into a deterministic in-memory adjacency.
pub fn adjacency_projection(conn: &Connection) -> GraphResult<AdjacencyProjection> {
    let mut edges = load_edges(conn)?;
    edges.sort_by(|left, right| {
        edge_sort_key(left)
            .cmp(&edge_sort_key(right))
            .then_with(|| left.weight.total_cmp(&right.weight))
    });
    let mut outgoing: BTreeMap<NodeRef, Vec<usize>> = BTreeMap::new();
    let mut nodes: BTreeSet<NodeRef> = BTreeSet::new();
    for (index, edge) in edges.iter().enumerate() {
        outgoing.entry(edge.from.clone()).or_default().push(index);
        nodes.insert(edge.from.clone());
        nodes.insert(edge.to.clone());
    }
    Ok(AdjacencyProjection {
        edges,
        outgoing,
        nodes,
    })
}

fn edge_sort_key(edge: &GraphEdge) -> (&'static str, &str, &'static str, &'static str, &str) {
    (
        edge.from.kind.as_str(),
        edge.from.key.as_str(),
        edge.kind.as_str(),
        edge.to.kind.as_str(),
        edge.to.key.as_str(),
    )
}

/// Bounds of a bounded traversal: depth plus minimum edge weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraversalBounds {
    /// Maximum number of hops from the seed (`0` returns no neighbours).
    pub max_depth: u32,
    /// Minimum edge weight traversed (inclusive), within `[0, 1]`.
    pub min_weight: f64,
}

impl TraversalBounds {
    /// Validated constructor: refuses depth beyond [`MAX_TRAVERSAL_DEPTH`] and
    /// weights outside `[0, 1]`.
    pub fn new(max_depth: u32, min_weight: f64) -> GraphResult<Self> {
        if max_depth > MAX_TRAVERSAL_DEPTH {
            return Err(GraphError::InvalidBounds(format!(
                "max_depth {max_depth} exceeds the hard limit {MAX_TRAVERSAL_DEPTH}"
            )));
        }
        if !min_weight.is_finite() || !(0.0..=1.0).contains(&min_weight) {
            return Err(GraphError::InvalidBounds(format!(
                "min_weight must be finite and within [0.0, 1.0], got {min_weight}"
            )));
        }
        Ok(Self {
            max_depth,
            min_weight,
        })
    }
}

impl Default for TraversalBounds {
    fn default() -> Self {
        Self {
            max_depth: 1,
            min_weight: DEFAULT_MIN_WEIGHT,
        }
    }
}

/// One node reached by a bounded traversal.
#[derive(Debug, Clone, PartialEq)]
pub struct Neighbor {
    /// Reached node.
    pub node: NodeRef,
    /// Hop distance from the seed (>= 1).
    pub depth: u32,
    /// Bottleneck weight of the best path (minimum edge weight along it).
    pub weight: f64,
    /// Kind of the final edge that reached the node.
    pub kind: RelationKind,
    /// Node the final edge came from.
    pub from: NodeRef,
}

/// Bounded outgoing traversal from `seed`: at most `max_depth` hops, following
/// only edges with `weight >= min_weight`.
///
/// Deterministic: level by level, and inside a level ordered by bottleneck
/// weight (heaviest first), then edge kind, then node kind and key. The seed is
/// never returned and cycles terminate.
pub fn neighbors(
    conn: &Connection,
    seed: &NodeRef,
    bounds: &TraversalBounds,
) -> GraphResult<Vec<Neighbor>> {
    // Re-validate a caller-built bounds struct before walking.
    let bounds = TraversalBounds::new(bounds.max_depth, bounds.min_weight)?;
    let projection = adjacency_projection(conn)?;
    let seed = seed.normalize()?;

    let mut visited: BTreeSet<NodeRef> = BTreeSet::new();
    visited.insert(seed.clone());
    let mut frontier: BTreeMap<NodeRef, f64> = BTreeMap::new();
    frontier.insert(seed, 1.0);
    let mut reached: Vec<Neighbor> = Vec::new();

    for depth in 1..=bounds.max_depth {
        if frontier.is_empty() {
            break;
        }
        let mut next: BTreeMap<NodeRef, (f64, RelationKind, NodeRef)> = BTreeMap::new();
        for (node, node_weight) in &frontier {
            for edge in projection.outgoing(node) {
                if edge.weight < bounds.min_weight || visited.contains(&edge.to) {
                    continue;
                }
                let bottleneck = node_weight.min(edge.weight);
                let improves = next
                    .get(&edge.to)
                    .map(|(existing, _, _)| bottleneck > *existing)
                    .unwrap_or(true);
                if improves {
                    next.insert(edge.to.clone(), (bottleneck, edge.kind, node.clone()));
                }
            }
        }
        if next.is_empty() {
            break;
        }
        let mut level: Vec<Neighbor> = Vec::with_capacity(next.len());
        for (node, (weight, kind, from)) in &next {
            visited.insert(node.clone());
            level.push(Neighbor {
                node: node.clone(),
                depth,
                weight: *weight,
                kind: *kind,
                from: from.clone(),
            });
        }
        level.sort_by(|left, right| {
            right
                .weight
                .total_cmp(&left.weight)
                .then_with(|| left.kind.as_str().cmp(right.kind.as_str()))
                .then_with(|| left.node.kind.as_str().cmp(right.node.kind.as_str()))
                .then_with(|| left.node.key.cmp(&right.node.key))
        });
        reached.extend(level);
        frontier = next
            .into_iter()
            .map(|(node, (weight, _, _))| (node, weight))
            .collect();
    }
    Ok(reached)
}

/// Outcome of [`rebuild_from_records`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebuildReport {
    /// Canonical `records` rows scanned.
    pub records_scanned: usize,
    /// Distinct derived edges written.
    pub edges_written: usize,
    /// Derived edges present before the rebuild and cleared.
    pub edges_cleared: usize,
}

/// Minimal projection of one canonical `records` row that the graph derives from.
struct CanonicalGraphRow {
    id: String,
    entities: String,
    relations: String,
    kind: String,
    body: String,
    source: String,
}

fn scan_canonical_records(conn: &Connection) -> GraphResult<Vec<CanonicalGraphRow>> {
    if !table_exists(conn, "records")? {
        return Err(GraphError::MissingCanonicalTable("records"));
    }
    let mut statement = conn.prepare(
        "SELECT id, entities, relations, kind, body, source FROM records ORDER BY id",
    )?;
    let rows = statement
        .query_map([], |row| {
            Ok(CanonicalGraphRow {
                id: row.get(0)?,
                entities: row.get(1)?,
                relations: row.get(2)?,
                kind: row.get(3)?,
                body: row.get(4)?,
                source: row.get(5)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Derives the edges one canonical row contributes:
/// * record -> entity (`mentions`, weight 1.0) per indexed entity key;
/// * record -> record for every typed relation;
/// * entity -> entity for a `Relational` (kind G) body's endpoints.
fn derive_edges(row: &CanonicalGraphRow) -> GraphResult<Vec<GraphEdge>> {
    let id = MemoryId::new(row.id.as_str()).map_err(|error| {
        GraphError::CorruptCanonical(format!("invalid record id {:?}: {error}", row.id))
    })?;
    let from_record = NodeRef::record(&id);
    let source: SourceRef = serde_json::from_str(&row.source).map_err(|error| {
        GraphError::CorruptCanonical(format!("record {:?}: corrupt source: {error}", row.id))
    })?;
    let entities: Vec<EntityKey> = serde_json::from_str(&row.entities).map_err(|error| {
        GraphError::CorruptCanonical(format!("record {:?}: corrupt entities: {error}", row.id))
    })?;
    let relations: Vec<Relation> = serde_json::from_str(&row.relations).map_err(|error| {
        GraphError::CorruptCanonical(format!("record {:?}: corrupt relations: {error}", row.id))
    })?;

    let mut edges: Vec<GraphEdge> = Vec::new();
    for entity in entities {
        let to = NodeRef::entity(entity.as_str()).map_err(|error| {
            GraphError::CorruptCanonical(format!(
                "record {:?}: invalid entity key: {error}",
                row.id
            ))
        })?;
        edges.push(
            GraphEdge::new(
                from_record.clone(),
                to,
                RelationKind::Mentions,
                1.0,
                source.clone(),
            )
            .map_err(|error| {
                GraphError::CorruptCanonical(format!("record {:?}: {error}", row.id))
            })?,
        );
    }
    for relation in relations {
        relation.validate().map_err(|error| {
            GraphError::CorruptCanonical(format!("record {:?}: invalid relation: {error}", row.id))
        })?;
        edges.push(
            GraphEdge::new(
                NodeRef::record(&relation.from),
                NodeRef::record(&relation.to),
                relation.kind,
                relation.weight,
                relation.provenance.clone(),
            )
            .map_err(|error| {
                GraphError::CorruptCanonical(format!("record {:?}: {error}", row.id))
            })?,
        );
    }
    if row.kind == "relational" {
        let body: KindBody = serde_json::from_str(&row.body).map_err(|error| {
            GraphError::CorruptCanonical(format!(
                "record {:?}: corrupt relational body: {error}",
                row.id
            ))
        })?;
        if let KindBody::Relational(relational) = body {
            relational.validate().map_err(|error| {
                GraphError::CorruptCanonical(format!(
                    "record {:?}: invalid relational body: {error}",
                    row.id
                ))
            })?;
            let (left, right) = relational.endpoints;
            let from = NodeRef::entity(left.as_str()).map_err(|error| {
                GraphError::CorruptCanonical(format!(
                    "record {:?}: invalid entity endpoint: {error}",
                    row.id
                ))
            })?;
            let to = NodeRef::entity(right.as_str()).map_err(|error| {
                GraphError::CorruptCanonical(format!(
                    "record {:?}: invalid entity endpoint: {error}",
                    row.id
                ))
            })?;
            edges.push(
                GraphEdge::new(from, to, relational.relation_kind, 1.0, source.clone())
                    .map_err(|error| {
                        GraphError::CorruptCanonical(format!("record {:?}: {error}", row.id))
                    })?,
            );
        }
    }
    Ok(edges)
}

/// The full edge set the canonical records imply, keyed by edge identity.
fn expected_edges(rows: &[CanonicalGraphRow]) -> GraphResult<BTreeMap<EdgeKey, GraphEdge>> {
    let mut expected: BTreeMap<EdgeKey, GraphEdge> = BTreeMap::new();
    for row in rows {
        for edge in derive_edges(row)? {
            expected.insert(edge_key(&edge), edge);
        }
    }
    Ok(expected)
}

/// Rebuilds the derived edge tables from the canonical `records` table.
///
/// Atomic: clears and rewrites `graph_edges` inside one transaction, so a
/// failure leaves no partial adjacency behind. Idempotent: a second rebuild
/// produces byte-identical rows.
pub fn rebuild_from_records(conn: &Connection) -> GraphResult<RebuildReport> {
    if !table_exists(conn, "records")? {
        return Err(GraphError::MissingCanonicalTable("records"));
    }
    ensure_graph_schema(conn)?;
    let rows = scan_canonical_records(conn)?;
    let expected = expected_edges(&rows)?;

    let transaction = conn.unchecked_transaction()?;
    let edges_cleared = count_edges(&transaction)?;
    transaction.execute("DELETE FROM graph_edges", [])?;
    for edge in expected.values() {
        write_edge(&transaction, edge)?;
    }
    transaction.commit()?;
    Ok(RebuildReport {
        records_scanned: rows.len(),
        edges_written: expected.len(),
        edges_cleared,
    })
}

fn count_edges(conn: &Connection) -> GraphResult<usize> {
    let count: i64 = conn.query_row("SELECT count(*) FROM graph_edges", [], |row| row.get(0))?;
    Ok(usize::try_from(count).unwrap_or(0))
}

/// Structured kind of one graph verification problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphProblemKind {
    /// The derived graph tables are missing.
    MissingSchema,
    /// `graph_meta.index_version` is missing, unreadable or not this build's.
    IndexVersionMismatch,
    /// A stored row could not be decoded (unknown node kind, non-canonical key,
    /// corrupt provenance).
    InvalidRow,
    /// A stored edge weight is not finite or outside `[0, 1]`.
    InvalidWeight,
    /// A stored edge kind is not part of the closed relation vocabulary.
    UnknownEdgeKind,
    /// A record endpoint is absent from the canonical `records` table.
    DanglingRecordEndpoint,
    /// A canonical edge is absent from the derived table.
    MissingEdge,
    /// A derived edge is not implied by any canonical record.
    ExtraEdge,
    /// A derived edge diverges from the canonical one (weight or provenance).
    DivergentEdge,
    /// The canonical `records` table is missing, so reconciliation is impossible.
    MissingCanonicalTable,
}

impl GraphProblemKind {
    /// Closed serialized name of the problem kind.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MissingSchema => "missing_schema",
            Self::IndexVersionMismatch => "index_version_mismatch",
            Self::InvalidRow => "invalid_row",
            Self::InvalidWeight => "invalid_weight",
            Self::UnknownEdgeKind => "unknown_edge_kind",
            Self::DanglingRecordEndpoint => "dangling_record_endpoint",
            Self::MissingEdge => "missing_edge",
            Self::ExtraEdge => "extra_edge",
            Self::DivergentEdge => "divergent_edge",
            Self::MissingCanonicalTable => "missing_canonical_table",
        }
    }
}

/// One structured verification problem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphProblem {
    /// Closed problem kind.
    pub kind: GraphProblemKind,
    /// Human- and machine-readable detail (never carries record content).
    pub detail: String,
}

/// Structured verification report of the derived graph layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphVerifyReport {
    /// True only when `problems` is empty.
    pub ok: bool,
    /// Number of stored derived edge rows.
    pub edge_count: usize,
    /// Number of distinct endpoint nodes across valid stored rows.
    pub node_count: usize,
    /// Every detected problem, in detection order.
    pub problems: Vec<GraphProblem>,
}

/// Verifies the derived graph against the canonical `records` table:
/// schema presence, index version, row validity, dangling record endpoints and
/// full count/content reconciliation of the derived edges.
pub fn verify_graph(conn: &Connection) -> GraphResult<GraphVerifyReport> {
    let mut problems: Vec<GraphProblem> = Vec::new();
    if !table_exists(conn, "graph_edges")? || !table_exists(conn, "graph_meta")? {
        problems.push(GraphProblem {
            kind: GraphProblemKind::MissingSchema,
            detail: "graph_edges and graph_meta tables are missing".to_string(),
        });
        return Ok(GraphVerifyReport {
            ok: false,
            edge_count: 0,
            node_count: 0,
            problems,
        });
    }

    match read_index_version(conn)? {
        Some(raw) => match raw.parse::<u32>() {
            Ok(found) if found == GRAPH_INDEX_VERSION => {}
            Ok(found) => problems.push(GraphProblem {
                kind: GraphProblemKind::IndexVersionMismatch,
                detail: format!("graph index version {found}, expected {GRAPH_INDEX_VERSION}"),
            }),
            Err(_) => problems.push(GraphProblem {
                kind: GraphProblemKind::IndexVersionMismatch,
                detail: format!(
                    "graph index version {raw:?} is unreadable, expected {GRAPH_INDEX_VERSION}"
                ),
            }),
        },
        None => problems.push(GraphProblem {
            kind: GraphProblemKind::IndexVersionMismatch,
            detail: format!("graph index version is missing, expected {GRAPH_INDEX_VERSION}"),
        }),
    }

    let raw_rows = raw_edge_rows(conn)?;
    let edge_count = raw_rows.len();
    let mut stored: BTreeMap<EdgeKey, GraphEdge> = BTreeMap::new();
    let mut nodes: BTreeSet<NodeRef> = BTreeSet::new();
    for (from_kind, from_key, to_kind, to_key, kind, weight, provenance) in &raw_rows {
        let detail = format!("{from_kind}:{from_key} -> {to_kind}:{to_key} ({kind})");
        let from = match decode_node(from_kind, from_key) {
            Ok(node) => node,
            Err(error) => {
                problems.push(GraphProblem {
                    kind: GraphProblemKind::InvalidRow,
                    detail: format!("{detail}: {error}"),
                });
                continue;
            }
        };
        let to = match decode_node(to_kind, to_key) {
            Ok(node) => node,
            Err(error) => {
                problems.push(GraphProblem {
                    kind: GraphProblemKind::InvalidRow,
                    detail: format!("{detail}: {error}"),
                });
                continue;
            }
        };
        let parsed_kind = match kind_from_name(kind) {
            Ok(parsed) => parsed,
            Err(_) => {
                problems.push(GraphProblem {
                    kind: GraphProblemKind::UnknownEdgeKind,
                    detail: format!("{detail}: unknown kind {kind:?}"),
                });
                continue;
            }
        };
        if validate_weight("edge.weight", *weight).is_err() {
            problems.push(GraphProblem {
                kind: GraphProblemKind::InvalidWeight,
                detail: format!("{detail}: weight {weight}"),
            });
            continue;
        }
        let parsed_provenance = match decode_provenance(provenance) {
            Ok(parsed) => parsed,
            Err(error) => {
                problems.push(GraphProblem {
                    kind: GraphProblemKind::InvalidRow,
                    detail: format!("{detail}: {error}"),
                });
                continue;
            }
        };
        nodes.insert(from.clone());
        nodes.insert(to.clone());
        let edge = GraphEdge {
            from,
            to,
            kind: parsed_kind,
            weight: *weight,
            provenance: parsed_provenance,
        };
        stored.insert(edge_key(&edge), edge);
    }

    if !table_exists(conn, "records")? {
        problems.push(GraphProblem {
            kind: GraphProblemKind::MissingCanonicalTable,
            detail: "canonical records table is missing".to_string(),
        });
    } else {
        let rows = scan_canonical_records(conn)?;
        let record_ids: BTreeSet<&str> = rows.iter().map(|row| row.id.as_str()).collect();
        for edge in stored.values() {
            for node in [&edge.from, &edge.to] {
                if node.kind == NodeKind::Record && !record_ids.contains(node.key.as_str()) {
                    problems.push(GraphProblem {
                        kind: GraphProblemKind::DanglingRecordEndpoint,
                        detail: format!("record endpoint {:?} is absent from records", node.key),
                    });
                }
            }
        }
        match expected_edges(&rows) {
            Ok(expected) => {
                for (key, expected_edge) in &expected {
                    match stored.get(key) {
                        None => problems.push(GraphProblem {
                            kind: GraphProblemKind::MissingEdge,
                            detail: describe_edge(expected_edge),
                        }),
                        Some(stored_edge) => {
                            if stored_edge.weight != expected_edge.weight
                                || stored_edge.provenance != expected_edge.provenance
                            {
                                problems.push(GraphProblem {
                                    kind: GraphProblemKind::DivergentEdge,
                                    detail: describe_edge(expected_edge),
                                });
                            }
                        }
                    }
                }
                for (key, stored_edge) in &stored {
                    if !expected.contains_key(key) {
                        problems.push(GraphProblem {
                            kind: GraphProblemKind::ExtraEdge,
                            detail: describe_edge(stored_edge),
                        });
                    }
                }
            }
            Err(error) => problems.push(GraphProblem {
                kind: GraphProblemKind::InvalidRow,
                detail: format!("canonical records unreadable: {error}"),
            }),
        }
    }

    Ok(GraphVerifyReport {
        ok: problems.is_empty(),
        edge_count,
        node_count: nodes.len(),
        problems,
    })
}

fn describe_edge(edge: &GraphEdge) -> String {
    format!(
        "{}:{} -> {}:{} ({})",
        edge.from.kind.as_str(),
        edge.from.key,
        edge.to.kind.as_str(),
        edge.to.key,
        edge.kind.as_str()
    )
}
