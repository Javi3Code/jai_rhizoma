//! # rhizoma-view
//!
//! Rhizoma — the root network that remembers. Embeddable GPUI
//! memory-graph visualization for Rhizoma: every memory as a node,
//! every bitemporal relation as an edge, drawn with native canvas
//! painting — no webview, no HTML, no external assets.
//!
//! The crate is the implementation block of `odd/tasks/gpui-memory-view.md`
//! (T42 scaffold, T43 interactions), built from the design contract in
//! `design/memory-view/` (`GPUI-NOTES.md` + three artboards).
//!
//! ## Embedding API
//!
//! The view is a plain GPUI entity: the host owns the window and the
//! surrounding chrome; the module owns header strip, canvas, legend and
//! status bar. No global state, no host CSS — every colour is a theme
//! token. The host creates the entity with
//! `cx.new(|cx| MemoryView::new(model, cx))` and renders it in any sized
//! container (panel, tab, docked pane). See the [`view`] module docs for
//! the embedding snippet (available with the `ui` feature) and
//! `src/bin/memory-view-demo.rs` for a standalone host:
//! `cargo run --bin memory-view-demo [path/to/graph.json]` (falls back to
//! the seeded fixture in `fixtures/sample-graph.json`).
//!
//! ## JSON schema (`rhizoma-view/1`)
//!
//! Top-level object with `nodes` and `edges` arrays (see [`model`] for the
//! exact contract, required fields and validation rules). An optional
//! `schema` key must be [`model::SCHEMA_ID`] or the legacy
//! [`model::LEGACY_SCHEMA_ID`] (`jai-memory-view/1`, so an old exported
//! view still loads); any other id is rejected. The seeded fixture
//! fixture reproduces the design corpus: 16 nodes
//! (L0 1 · L1 2 · L2 7 · L3 2 · L4 2 · L5 2; semantic 7, episodic 3,
//! procedural 4, relational 2; 1 superseded, 1 flagged) and 15 edges
//! (1 closed with `temporal_change`, 1 conflict).
//!
//! ## Module map
//!
//! | Module | Role | Needs a window |
//! | --- | --- | --- |
//! | [`model`] | graph data contract: parse, validate, order, filter, selection/hover | no |
//! | [`layout`] | deterministic layouts (columns 01, radial 02, swimlane×time 03), fit, radii, edge controls | no |
//! | [`theme`] | `0xRRGGBB` tokens + kind/layer/state/edge mappings (observatory, cortex, graphite) | no |
//! | [`state`] | pure interaction session: display states, filters, inspector, timeline | no |
//! | [`view`] | the embeddable `MemoryView` GPUI entity (`ui` feature) | yes |
//!
//! ## Stated limits (T43)
//!
//! - Layouts 01 (layer columns), 02 (radial rings) and 03 (kind swimlanes
//!   × record date) ship; positions are computed per paint at demo scale —
//!   caching per `(dataset, layout, viewport)` is a later optimization.
//! - Canvas text (node id labels, edge labels, tooltips, selection
//!   callout) is painted with the window text system
//!   (`window.text_system().shape_line` + `ShapedLine::paint`); the
//!   system font is used throughout — the design's 9 px mono node labels
//!   are a documented deviation.
//! - Interactions shipped: click-select, drag-pan, wheel-zoom about the
//!   cursor (0.6×–2.4×), hover halo + tooltip, filter rail (layers, kinds,
//!   states, salience minimum), case-insensitive search, inspector with
//!   incident-edge navigation, timeline strip, layout/theme switchers,
//!   compact rail toggle, click-to-focus search + arrow-key node cycling,
//!   and the populated/loading/no-match/empty states.
//! - No network at runtime; the crate reads JSON from disk only.
//! - The Python packaging surface (`pyproject.toml`, `tests/`) is untouched
//!   by this crate; the exporter that produces this schema is T44
//!   (`src/memory_view_export.py`).

pub mod layout;
pub mod model;
pub mod state;
pub mod theme;

#[cfg(feature = "ui")]
pub mod view;

pub use layout::{
    Band, KindBand, LayoutMode, Point, Transform, Viewport, compute_layout, layout_design,
};
pub use model::{
    Edge, Filter, Interaction, Kind, Layer, LEGACY_SCHEMA_ID, MemoryGraphModel, ModelError, Node,
    Scope, SCHEMA_ID, State, StatusCounts, VisibleCounts,
};
pub use state::{
    DisplayState, EdgeDirection, InspectorData, MonthCell, RelatedEdge, Timeline, ViewSession,
};
pub use theme::{NodePaint, Palette};

#[cfg(feature = "ui")]
pub use view::{Camera, MemoryView};