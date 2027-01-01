//! `rhizoma-graph` — relational graph and ontology layer (ADR-007).
//!
//! Three layers, all derived or pure:
//!
//! * **Entity identity canonicalisation** ([`canonical_key`]): resolve-only,
//!   deterministic, idempotent, blank-refusing, with an optional bounded LRU
//!   memo ([`CanonicalKeyCache`]).
//! * **Typed ontology** ([`Ontology`]): concept types with multiple inheritance,
//!   cached subtype closure invalidated on every schema mutation, deterministic
//!   topological order and loud cycle refusal.
//! * **Derived graph tables** on an injected `&rusqlite::Connection`
//!   ([`ensure_graph_schema`], [`upsert_edge`], [`delete_edge`], [`neighbors`],
//!   [`adjacency_projection`], [`rebuild_from_records`], [`verify_graph`]): the
//!   crate never depends on `rhizoma-storage` (ADR-003 rule 1) and declares its
//!   own `graph_meta`/`graph_edges` tables, rebuildable from the canonical
//!   `records` projection byte-for-byte (ADR-007).
//! * **Anchor-link construction mode** ([`anchor_links`], M6
//!   absorption-promotion-2027-01): a second derived, disposable layer
//!   (`anchor_link_meta`/`anchor_link_postings`/`anchor_link_edges`) that
//!   links canonical records through shared lightweight anchors — keyword
//!   tokens from the workspace tokenizer plus canonical entity keys — with
//!   incremental linking, rebuild reconciliation and structured verification.
//!   Construction only: no query-time propagation, no LLM call.

#![forbid(unsafe_code)]

mod anchor_links;
mod canonical;
mod error;
mod graph;
mod ontology;

pub use anchor_links::{
    ANCHOR_FANOUT_CAP, ANCHOR_LINK_INDEX_VERSION, AnchorLink, AnchorLinkProblem,
    AnchorLinkProblemKind, AnchorLinkRebuildReport, AnchorLinkReport, AnchorLinkVerifyReport,
    anchor_links_of, anchors_of, ensure_anchor_link_schema, extract_anchors, link_record,
    rebuild_anchor_links, verify_anchor_links,
};
pub use canonical::{CANONICAL_KEY_CACHE_SIZE, CanonicalKeyCache, canonical_key};
pub use error::{GraphError, GraphResult};
pub use graph::{
    AdjacencyProjection, DEFAULT_MIN_WEIGHT, GRAPH_INDEX_VERSION, GraphEdge, GraphProblem,
    GraphProblemKind, GraphVerifyReport, MAX_TRAVERSAL_DEPTH, Neighbor, NodeKind, NodeRef,
    RebuildReport, TraversalBounds, adjacency_projection, delete_edge, ensure_graph_schema,
    neighbors, rebuild_from_records, upsert_edge, verify_graph,
};
pub use ontology::{ConceptType, Ontology};
